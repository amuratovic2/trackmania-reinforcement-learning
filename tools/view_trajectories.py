"""Play back training episodes or manual telemetry on a top-down map."""

import argparse
import csv
from collections import defaultdict
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, CheckButtons, Slider
from shapely.geometry import shape
from shapely.plotting import patch_from_polygon

CAR_MARKER_SIZE = 32
TRAIL_MS = 500
DEFAULT_PLAYBACK_SPEED = 10


@dataclass
class Trajectory:
    generation: int
    time_ms: np.ndarray
    positions: np.ndarray
    respawns: np.ndarray
    end_reason: str

    def at(self, milliseconds):
        if not self.time_ms[0] <= milliseconds <= self.time_ms[-1]:
            return None
        index = int(np.searchsorted(self.time_ms, milliseconds, side="right")) - 1
        current = self.positions[index]
        if index + 1 == len(self.time_ms) or self.respawns[index] != self.respawns[index + 1]:
            return current
        fraction = (milliseconds - self.time_ms[index]) / (
            self.time_ms[index + 1] - self.time_ms[index]
        )
        return current + fraction * (self.positions[index + 1] - current)

    def recent_path(self, milliseconds, duration_ms, position):
        start, end = np.searchsorted(
            self.time_ms, [milliseconds - duration_ms, milliseconds], side="right"
        )
        if end == 0:
            return np.empty((0, 2)), np.empty(0)
        changes = np.flatnonzero(np.diff(self.respawns[max(0, start - 1):end]))
        if len(changes):
            start = max(0, start - 1) + changes[-1] + 1
        cutoff = milliseconds - duration_ms
        points = list(self.positions[start:end])
        times = list(self.time_ms[start:end])
        if start > 0 and start < end and self.respawns[start - 1] == self.respawns[start]:
            cutoff_point = self.at(cutoff)
            if cutoff_point is not None:
                points.insert(0, cutoff_point)
                times.insert(0, cutoff)
        if not points or self.time_ms[end - 1] != milliseconds:
            points.append(position)
            times.append(milliseconds)
        return np.asarray(points)[:, [0, 2]], milliseconds - np.asarray(times)


def load_manual_trajectories(path):
    """Read each observed start-to-finish or interrupted race from a telemetry log."""
    trajectories = []
    samples = []

    def save(reason):
        if len(samples) >= 2:
            times, positions, respawns = zip(*samples)
            trajectories.append(Trajectory(
                len(trajectories) + 1, np.array(times), np.array(positions),
                np.array(respawns), reason,
            ))
        samples.clear()

    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] != "step":
                continue
            time = row["race_time_ms"]
            if time < 0 or (samples and time < samples[-1][0]):
                save("incomplete")
            if not samples and time != 0:
                continue
            if "dynamics" not in row or "race" not in row:
                continue
            race = row["race"]
            sample = time, row["dynamics"]["position"], race["respawns"]
            if samples and time == samples[-1][0]:
                samples[-1] = sample
            else:
                samples.append(sample)
            if race["finished"]:
                save("finish")
    save("incomplete")
    return trajectories


def load_trajectories(path):
    if path.suffix.lower() == ".jsonl":
        return load_manual_trajectories(path)
    episodes = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if None in row.values():
                continue
            episodes.setdefault(int(row["episode"]), []).append(row)
    trajectories = []
    for rows in episodes.values():
        if len(rows) < 2:
            continue
        if "generation" in rows[0]:
            generation = int(rows[0]["generation"])
        else:
            generation = next(int(row["rollout"]) for row in rows if row["rollout"])
        trajectories.append(Trajectory(
            generation,
            np.array([int(row["race_time_ms"]) for row in rows]),
            np.array([[float(row[axis]) for axis in ("x", "y", "z")] for row in rows]),
            np.array([int(row["respawns"]) for row in rows]),
            rows[-1]["end_reason"] or "incomplete",
        ))
    return trajectories


def view(trajectories, track_dir, snapshot, at_seconds):
    track = json.loads((track_dir / "segment_graph.json").read_text())
    runs_by_generation = defaultdict(list)
    for run in trajectories:
        runs_by_generation[run.generation].append(run)
    generations = sorted(runs_by_generation)
    generation = generations[0]
    durations = {
        number: max(run.time_ms[-1] for run in runs) / 1000
        for number, runs in runs_by_generation.items()
    }
    all_duration = max(durations.values())
    show_all = False
    cmap = plt.get_cmap("plasma")
    generation_colors = {
        number: cmap(0.15 + 0.75 * index / max(1, len(generations) - 1))
        for index, number in enumerate(generations)
    }

    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(bottom=0.25 if snapshot is None else 0.08)
    for segment in track["segments"]:
        ax.add_patch(patch_from_polygon(
            shape(segment["geometry"]), facecolor="#e1e7ee", edgecolor="#b8c2ce",
            linewidth=0.35,
        ))
    ax.autoscale_view()
    ax.set(xlabel="X (m)", ylabel="Z (m)", aspect="equal")
    ax.invert_yaxis()
    ax.set_autoscale_on(False)
    trails = ax.scatter([], [], s=CAR_MARKER_SIZE, linewidths=0, zorder=2)
    ghosts = ax.scatter(
        [], [], s=CAR_MARKER_SIZE, edgecolors="#292d33", linewidths=0.45, zorder=3
    )

    def draw(seconds):
        active = []
        active_colors = []
        dots = []
        dot_colors = []
        selected = trajectories if show_all else runs_by_generation[generation]
        milliseconds = seconds * 1000
        for run in selected:
            position = run.at(milliseconds)
            if position is None:
                continue
            color = generation_colors[run.generation]
            path, ages = run.recent_path(milliseconds, TRAIL_MS, position)
            dots.extend(path[:-1])
            dot_colors.extend(
                (*color[:3], 0.55 * max(0, 1 - age / TRAIL_MS))
                for age in ages[:-1]
            )
            active.append(position[[0, 2]])
            active_colors.append(color)

        trails.set_offsets(np.asarray(dots).reshape(-1, 2))
        trails.set_facecolors(dot_colors)
        offsets = np.asarray(active).reshape(-1, 2)
        ghosts.set_offsets(offsets)
        ghosts.set_facecolors(active_colors)

        finishes = sum(run.end_reason == "finish" for run in selected)
        label = "All generations" if show_all else f"Generation {generation}"
        ax.set_title(
            f"{track_dir.name}  |  {label}  |  {seconds:.2f} s\n"
            f"{len(active)}/{len(selected)} cars  |  {finishes} finishes"
        )
        fig.canvas.draw_idle()

    if snapshot is not None:
        draw(min(at_seconds, durations[generation]))
        fig.savefig(snapshot, dpi=160)
        plt.close(fig)
        return

    time = Slider(
        fig.add_axes([0.18, 0.16, 0.62, 0.032]), "Time (s)", 0,
        durations[generation], valinit=0, valfmt="%.2f",
    )
    select_generation = Slider(
        fig.add_axes([0.18, 0.11, 0.62, 0.032]), "Generation", generations[0],
        max(generations[0] + 1, generations[-1]), valinit=generation,
        valstep=generations, valfmt="%d",
    )
    if len(generations) == 1:
        select_generation.set_active(False)
    previous_generation = Button(fig.add_axes([0.86, 0.106, 0.045, 0.04]), "‹")
    next_generation = Button(fig.add_axes([0.915, 0.106, 0.045, 0.04]), "›")
    speed = Slider(
        fig.add_axes([0.18, 0.06, 0.45, 0.032]), "Speed", 0.25, 30,
        valinit=DEFAULT_PLAYBACK_SPEED,
        valstep=[0.25, 0.5, 1, 2, 3, 4, 5, 7.5, 10, 12.5, 15, 20, 25, 30],
        valfmt="%g×",
    )
    play = Button(fig.add_axes([0.7, 0.04, 0.15, 0.05]), "Play")
    all_generations = CheckButtons(fig.add_axes([0.18, 0.012, 0.25, 0.035]), ["All generations"])
    timer = fig.canvas.new_timer(interval=30)
    last_tick = None

    def duration():
        return all_duration if show_all else durations[generation]

    def reset_timeline():
        time.valmax = duration()
        time.ax.set_xlim(0, time.valmax)
        time.set_val(0)

    def pause():
        nonlocal last_tick
        last_tick = None
        timer.stop()
        play.label.set_text("Play")
        fig.canvas.draw_idle()

    def advance():
        nonlocal last_tick
        if last_tick is None:
            return
        now = perf_counter()
        seconds = min(time.val + (now - last_tick) * speed.val, duration())
        last_tick = now
        time.set_val(seconds)
        if seconds >= duration():
            index = generations.index(generation)
            if show_all or index == len(generations) - 1:
                pause()
            else:
                select_generation.set_val(generations[index + 1])

    def toggle(_):
        nonlocal last_tick
        if last_tick is not None:
            pause()
            return
        if time.val >= duration():
            reset_timeline()
        play.label.set_text("Pause")
        fig.canvas.draw_idle()
        last_tick = perf_counter()
        timer.start()

    def change_generation(value):
        nonlocal generation
        generation = int(value)
        reset_timeline()

    def change_mode(_):
        nonlocal show_all
        show_all = all_generations.get_status()[0]
        select_generation.set_active(not show_all and len(generations) > 1)
        reset_timeline()

    def change_speed(_):
        nonlocal last_tick
        if last_tick is not None:
            last_tick = perf_counter()

    def move_generation(offset):
        if show_all:
            return
        index = generations.index(generation) + offset
        if 0 <= index < len(generations):
            select_generation.set_val(generations[index])

    timer.add_callback(advance)
    play.on_clicked(toggle)
    time.on_changed(draw)
    select_generation.on_changed(change_generation)
    previous_generation.on_clicked(lambda _: move_generation(-1))
    next_generation.on_clicked(lambda _: move_generation(1))
    speed.on_changed(change_speed)
    all_generations.on_clicked(change_mode)
    draw(0)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--track-dir", type=Path, default=Path("data/tracks/A01"))
    parser.add_argument("--snapshot", type=Path, help="Save a PNG instead of opening a window")
    parser.add_argument("--at-seconds", type=float, default=3.0)
    args = parser.parse_args()
    if not np.isfinite(args.at_seconds) or args.at_seconds < 0:
        parser.error("Snapshot time must be finite and nonnegative")
    trajectories = load_trajectories(args.recording)
    if not trajectories:
        parser.error("Recording contains no driven episodes.")
    view(trajectories, args.track_dir, args.snapshot, args.at_seconds)


if __name__ == "__main__":
    main()
