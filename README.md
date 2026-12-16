# TrackMania RL · Initial game connection

This snapshot reconstructs the earliest available version from the source files saved in VS Code Local History on 28 November 2026. The dependency pin and these instructions were added to make the historical code easier to run.

With Python 3.12, install the client dependency using `python -m pip install -r requirements.txt`. Start TrackMania Nations Forever with TMInterface and the Python_Link plugin on port 8478. Run the scripts individually while a track is loaded.

- `python test_connection.py` checks the connection.
- `python test_telemetry.py` reads game telemetry.
- `python test_controls.py` tests driving inputs.
- `python benchmark.py` benchmarks communication with the game.

## A01 track geometry

Adnan Ćorović contributed the initial track processing and viewer. This milestone uses archived source files and the prepared A01 data with 4 m navigation sampling.

Open the archived track from the repository root with `python -m map_processing.view_track data/tracks/A01/geometry_enriched.npz`. The viewer uses local data and opens a desktop window.

To extract a new track with the team's existing TMNF-C extractor image, run the following commands. Set `GAME` to the directory of your own TMNF installation and set `TRACK` to a Challenge.Gbx path relative to that directory.

```sh
GAME="/path/to/TmNationsForever"
TRACK="GameData/Tracks/Campaigns/Nations/White/A01-Race.Challenge.Gbx"
OUTPUT=data/tracks/A01-rebuild
docker run --rm -v "$GAME:/game:ro" -v "$PWD:/project" -v tmnf-assets-cache:/cache \
  --entrypoint python3 tmnf-extractor:1.0 /project/map_processing/inventory.py \
  "/game/$TRACK" --packs /game/Packs --cache /cache/game --output "/project/$OUTPUT"
python -m map_processing.enrich_geometry "$OUTPUT/geometry_direct.npz" --output "$OUTPUT/geometry_enriched.npz"
python -m map_processing.waypoints "$OUTPUT"
python -m map_processing.surface_sampling "$OUTPUT/geometry_enriched.npz" --spacing 4
python -m map_processing.connectivity "$OUTPUT"
```

## A01 live tracking

Run `python live_tracking.py` with A01 loaded and Python_Link active. Drive manually and stop with Ctrl+C. The script writes segment, checkpoint and position data to `runs/a01-live.csv`. Move an existing recording before starting another.

The prepared segment graph is included. To rebuild it from the included navigation and jump data, run `python -m map_processing.segment_compiler data/tracks/A01`. Classify a prepared track with `python -m map_processing.surface_quality <track-directory>` and then repeat with `--classify`. Use `python -m map_processing.forward_jumps <track-directory>` to find potential jumps and write forward reachability data. These commands regenerate outputs in the track directory.

## Progress rewards

Compile progress values for a prepared track with `python -m reward_system.reward_compiler <track-directory>`. The compiler reads the segment graph and waypoints and writes `reward_values.json` and `reward_values.npz` in the same directory.

## PPO training

Load the matching track in TMNF with Python_Link running, then start a brief training run.

```sh
./train new 1 A01
```

Use a different prepared track name or pass its directory with `--track-dir`. The trainer collects ten attempts per generation, updates the policy and saves a PPO checkpoint, trajectories and metrics under `runs/`. Use `./train resume runs/RUN-DIRECTORY 1` to add a generation or `./train --help` to list the available commands.

## Training by section

Start a section run from an existing full-race checkpoint on the same prepared track.

```sh
./train section 50 A01 --end CP1
./train section 10 A01 --end CP1 --resume --capture
./train section 50 A01 --start CP1 --end finish
```

The first command trains from the start to the selected checkpoint. Use `--capture` to save simulation states on confirmed crossings. A checkpoint-to-finish run uses moving starts collected with the source section policy. Use `--resume` to continue the selected section.
