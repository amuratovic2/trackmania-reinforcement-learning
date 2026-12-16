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

## Prepare a track

With the team's TMNF-C image `tmnf-extractor:1.0` available in Docker, pass a challenge file and a new output directory.

```sh
./prepare-track "/path/to/Track.Challenge.Gbx" data/tracks/MyTrack \
  --game-dir "/path/to/TmNationsForever"
```

The command extracts the track geometry, builds navigation and jump data, and compiles segments and rewards. Add `--road-candidates` to restrict navigation sampling to road block families.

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

## Inspect track layers

Open a prepared map with `python -m map_processing.view_track data/tracks/MyTrack/geometry_enriched.npz`. The viewer can open geometry before processing finishes. Use the layer controls to inspect navigation samples, graph connections, surface classification and jump corridors as their data becomes available. Run with `--help` to see the optional route and checkpoint layers.

## Diagnostics

```sh
python -m tools.check_connection
python -m tools.check_telemetry
python -m tools.check_controls
python -m tools.benchmark
python -m tools.live_tracking --track-dir data/tracks/A01 --output runs/a01-live.csv
python -m tools.record_telemetry --output runs/a01-telemetry.jsonl

python -m map_processing.view_track data/tracks/A01/geometry_enriched.npz
```

Run the TMInterface tools individually. The controls check and benchmark send inputs to the game. Live tracking records manual driving to CSV. Use a different output filename for each recording.

To check telemetry, start the recorder, load A01, and drive manually. Wait briefly at the start, accelerate straight, turn, cross the checkpoints, and respawn once. Record a jump and landing and, if possible, a valid finish. Press Ctrl+C to stop. JSONL contains one record per step or event. Checkpoint and lap events use the timestamp of the last received simulation step.

To include the inputs used by a fresh training run, pass the prepared map to the recorder. Each active driving snapshot then includes a named `observation` object alongside the raw state. The four control inputs come from the manual driver's state in the snapshot. They are recorded as null when TMInterface omits the input state block.

```sh
python -m tools.record_telemetry --track-dir data/tracks/A01 --output runs/a01-manual-sensors.jsonl
```

After recording `runs/a01-telemetry.jsonl` with the command above, compare the observations offline. For a recording from another map, pass its prepared directory with `--track-dir`.

```sh
python -m tools.compare_observations runs/a01-telemetry.jsonl
python -m tools.compare_observations runs/a01-telemetry.jsonl --include-environment
```

The comparison uses airborne periods with at least five consecutive samples without wheel contact. The first subsequent contact marks the reference landing. It reports the earliest geometric candidate in the last three seconds before takeoff within 40 m of that landing. The same rule applies to the 8 m and 24 m probes, graph jump endpoints, surface samples after the jump, and the combined method.

The surface method uses one existing navigation sample from the target segment and each drivable successor up to 20 links ahead, including branches. It measures coverage from track geometry. Timing starts with decoded data and includes car localization and lookup of precomputed candidates.

For offline track checks, pass a track directory to `python -m map_processing.test_collision`, `python -m map_processing.test_segment_tracker`, or `python -m reward_system.test_rewards`.
