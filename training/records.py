"""Manage TMNF record replays and prepare tracks for reloading."""
import json
import re
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree


def replay_best(run):
    return min((int(path.name.split("-", 1)[0])
                for path in (run / "replays").glob("[0-9]*-*.Replay.Gbx")), default=None)


def track_metadata(track_dir):
    metadata = track_dir / "metadata.json"
    if metadata.is_file():
        return json.loads(metadata.read_text())
    return {}


def track_checksum(track_dir):
    return track_metadata(track_dir).get("sha256")


def autosave_best(game_replays, map_uid):
    if not map_uid:
        return None
    times = []
    for path in (game_replays / "Autosaves").glob("*"):
        if not path.name.lower().endswith(".replay.gbx"):
            continue
        try:
            with path.open("rb") as replay:
                header = replay.read(65536)
            if not header.startswith(b"GBX"):
                continue
            start = header.find(b'<header type="replay"')
            end = header.find(b"</header>", start)
            if start < 0 or end < 0:
                continue
            metadata = ElementTree.fromstring(header[start:end + len(b"</header>")])
            challenge, result = metadata.find("challenge"), metadata.find("times")
            if challenge is None or challenge.get("uid") != map_uid or result is None:
                continue
            time_ms = int(result.get("best", "0"))
            if time_ms > 0:
                times.append(time_ms)
        except (OSError, ValueError, ElementTree.ParseError):
            continue
    return min(times, default=None)


def record_finishes(run, track_dir):
    folder = run / "replays"
    game_replays = (
        Path.home() / "Library/TrackManiaMacOS/saves/tmnf/TmForever/Tracks/Replays"
    )
    best = replay_best(run)
    metadata = track_metadata(track_dir)
    map_uid = metadata.get("map_uid")
    game_best = autosave_best(game_replays, map_uid)
    map_best = min((time for time in (best, game_best) if time is not None), default=None)
    title = metadata.get("map_name") or track_dir.name
    map_name = re.sub(r"[^A-Za-z0-9_-]+", "-", title).strip("-_")[:80] or "Track"
    checksum = metadata.get("sha256")
    for path in run.parent.glob("*/config.json"):
        other = Path(json.loads(path.read_text())["track_dir"])
        other_metadata = track_metadata(other)
        same_uid = map_uid and map_uid == other_metadata.get("map_uid")
        same_checksum = checksum and checksum == other_metadata.get("sha256")
        if other.resolve() == track_dir.resolve() or same_uid or same_checksum:
            candidate = replay_best(path.parent)
            if candidate is not None and (map_best is None or candidate < map_best):
                map_best = candidate
    if map_best is not None:
        print(f"Local track record to beat: {map_best / 1000:.3f} s", flush=True)

    def record(client, time_ms):
        nonlocal best, map_best
        if time_ms <= 0 or (best is not None and time_ms >= best):
            return
        try:
            folder.mkdir(exist_ok=True)
            stem = f"{time_ms:06d}-{map_name}"
            name = f"{stem}.Replay.Gbx"
            suffix = 2
            while (folder / name).exists() or (game_replays / f"TrackmaniaRL-{name}").exists():
                name = f"{stem}-{suffix}.Replay.Gbx"
                suffix += 1
            game_name = f"TrackmaniaRL-{name}"
            client.save_replay(game_name)
            data = (game_replays / game_name).read_bytes()
            if not data.startswith(b"GBX") or len(data) <= 3:
                raise ValueError("TMInterface did not produce a GBX replay.")
            pending = folder / f".{name}.tmp"
            pending.write_bytes(data)
            saved = pending.replace(folder / name)
        except (OSError, ValueError) as error:
            print(f"  Could not verify the replay for {time_ms / 1000:.3f} s ({error}).", flush=True)
            return
        best = time_ms
        print(f"  New training record, {time_ms / 1000:.3f} s. Replay: {saved}", flush=True)
        if map_best is None or time_ms < map_best:
            map_best = time_ms
            return True
        return False

    return record


def prepare_reload_map(track_dir):
    checksum = track_checksum(track_dir)
    if not checksum:
        return None
    installation = Path.home() / "Library/TrackManiaMacOS"
    challenges = installation / "saves/tmnf/TmForever/Tracks/Challenges"
    campaign = (installation / "games/tmnf/prefix/drive_c/Program Files (x86)"
                / "TmNationsForever/GameData/Tracks/Campaigns/Nations")
    name = f"{checksum}.Challenge.Gbx"
    target = challenges / "TrackmaniaRL" / name
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == checksum:
        return f'"Challenges/TrackmaniaRL/{name}"'
    for root in (campaign, challenges):
        for source in root.rglob("*"):
            if not source.name.lower().endswith(".challenge.gbx") or not source.is_file():
                continue
            data = source.read_bytes()
            if sha256(data).hexdigest() == checksum:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                return f'"Challenges/TrackmaniaRL/{name}"'
    print("Source GBX not found. Records will be saved as replays only.", flush=True)
    return None
