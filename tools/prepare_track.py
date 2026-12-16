"""Extract and prepare a TMNF track from its Challenge.Gbx file."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_GAME_DIR = (
    Path.home() / "Library/TrackManiaMacOS/games/tmnf/prefix/drive_c"
    / "Program Files (x86)/TmNationsForever"
)


def prepare_track(source, output, game_dir, *, road_candidates):
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        stage = Path(directory) / "track"
        stage.mkdir()
        subprocess.run(
            [
                "docker", "run", "--rm",
                "-v", f"{game_dir}:/game:ro",
                "-v", f"{PROJECT_DIR}:/project:ro",
                "-v", f"{source.parent}:/input:ro",
                "-v", f"{stage}:/output",
                "-v", "tmnf-assets-cache:/cache",
                "--entrypoint", "python3", "tmnf-extractor:1.0",
                "/project/map_processing/inventory.py", f"/input/{source.name}",
                "--packs", "/game/Packs", "--cache", "/cache/game",
                "--output", "/output",
            ],
            check=True,
        )

        geometry = str(stage / "geometry_enriched.npz")
        track = str(stage)
        sampling = ["map_processing.surface_sampling", geometry, "--spacing", "2"]
        if road_candidates:
            sampling.append("--road-candidates")

        for module, *args in (
            ("map_processing.enrich_geometry", str(stage / "geometry_direct.npz"), "--output", geometry),
            ("map_processing.waypoints", track),
            sampling,
            ("map_processing.connectivity", track),
            ("map_processing.surface_quality", track),
            ("map_processing.surface_quality", track, "--classify"),
            ("map_processing.forward_jumps", track),
            ("map_processing.distance_field", track),
            ("map_processing.segment_compiler", track, "--length", "16"),
            ("reward_system.reward_compiler", track),
        ):
            print(f"Running {module}", flush=True)
            subprocess.run([sys.executable, "-m", module, *args], cwd=PROJECT_DIR, check=True)

        # Reserve the destination before publishing. mkdir rejects an existing path.
        output.mkdir()
        try:
            stage.rename(output)
        except OSError:
            output.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="Path to the .Challenge.Gbx file")
    parser.add_argument("output", type=Path, help="New directory for the prepared track")
    parser.add_argument("--game-dir", type=Path, default=DEFAULT_GAME_DIR,
                        help="TMNF installation directory containing Packs")
    parser.add_argument("--road-candidates", action="store_true",
                        help="Restrict navigation sampling to road block families")
    args = parser.parse_args()

    source = args.map.expanduser().resolve()
    output = args.output.expanduser().absolute()
    game_dir = args.game_dir.expanduser().resolve()
    if not source.is_file() or not source.name.lower().endswith(".challenge.gbx"):
        parser.error(f"Expected an existing .Challenge.Gbx file: {source}")
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")
    if not (game_dir / "Packs").is_dir():
        parser.error(f"TMNF Packs directory not found in {game_dir}; set --game-dir")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        prepare_track(source, output, game_dir, road_candidates=args.road_candidates)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Track preparation failed in {error.cmd[0]} "
                       f"({' '.join(error.cmd[1:3])}), exit status {error.returncode}.\n")
    except OSError as error:
        parser.exit(1, f"Track preparation failed: {error}\n")

    print(f"Prepared track: {output}")


if __name__ == "__main__":
    main()
