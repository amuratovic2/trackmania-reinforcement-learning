# TrackMania RL

Train a PPO driving agent in TrackMania Nations Forever (TMNF). The project includes a track preparation pipeline, a 3D viewer for track geometry and navigation, and tools for recording telemetry and inspecting training runs.

Prepared data for A01, A02 and A03 is in `data/tracks/`. Use these tracks to explore the project before preparing a new map.

## Quick start

Run commands from the repository root. Use Python 3.12 and activate the virtual environment before running the Python examples.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python -m map_processing.view_track data/tracks/A01/geometry_enriched.npz
```

The tests and prepared-track viewer run offline. The viewer opens a desktop window. Use its layer controls to inspect geometry, checkpoints, jump corridors, segments, navigation samples, graph edges and surface classification. It can also open a partially processed map once `geometry_enriched.npz` exists.

## Command reference

| Task | Command |
| --- | --- |
| Prepare a map | `./prepare-track MAP.Challenge.Gbx data/tracks/MAP` |
| Inspect a map | `python -m map_processing.view_track data/tracks/MAP/geometry_enriched.npz` |
| Check the game connection | `python -m tools.check_connection` |
| Record raw telemetry | `python -m tools.record_telemetry --output runs/telemetry.jsonl` |
| Record live segment tracking | `python -m tools.live_tracking --track-dir data/tracks/MAP --output runs/live.csv` |
| Start training | `./train new 20 A01` |
| Continue the latest full-race run | `./train continue 5 A01` |
| Resume a specific run | `./train resume runs/RUN-DIRECTORY 5` |
| Train to a checkpoint | `./train section 50 A01 --end CP1` |
| Save a completed generation as a model | `./train save-model runs/RUN-DIRECTORY 20 my-model` |
| Drive with a saved model | `./train drive my-model A01` |
| Inspect training trajectories | `python -m tools.view_trajectories runs/RUN-DIRECTORY/trajectories.csv --track-dir data/tracks/A01` |

Use `./prepare-track --help`, `./train --help`, or `./train SUBCOMMAND --help` for argument details.

## Connect to the game

Live commands require TMNF, TMInterface and the Linesight `Python_Link.as` plugin. Install TMInterface and the plugin using the upstream setup instructions. If you launch through ModLoader, pass `/configstring="set custom_port 8478"` to configure the plugin port. Open the desired track in the game and run these checks against the local plugin at `127.0.0.1:8478`. [TMInterface installation](https://donadigo.com/tminterface/installation) · [Linesight plugin setup](https://linesight-rl.github.io/linesight/build/html/installation.html)

```sh
python -m tools.check_connection
python -m tools.check_telemetry
```

The [TMInterface integration directory](integrations/tminterface/) contains patches for replay saving and record-triggered map reload. The replay and reload code currently assumes the TrackManiaMacOS directory layout.

## Track preparation

Run from the repository root after completing local setup. Docker must be running with the TMNF-C image `tmnf-extractor:1.0` available locally. On a second machine, you can import a copy of the team's existing image with `docker image load -i tmnf-extractor.tar`. Export it from the working machine with `docker image save -o tmnf-extractor.tar tmnf-extractor:1.0`. Check that the image architecture matches the target Docker environment or that emulation is available. The extractor also needs the target machine's own TMNF game files. [TMNF-C asset setup](https://github.com/adonis-singh/TMNF-C/blob/main/docs/LOCAL_ASSETS.md) · [Docker image export](https://docs.docker.com/reference/cli/docker/image/save/)

```sh
./prepare-track "/path/to/MyTrack.Challenge.Gbx" data/tracks/MyTrack
```

The command extracts the track geometry, builds navigation samples and connections, and compiles the segment graph and rewards. It publishes the prepared directory after all steps succeed and requires a new output path. It uses the `tmnf-assets-cache` Docker volume and defaults to the TrackManiaMacOS installation. Pass `--game-dir "/path/to/TmNationsForever"` if the installation is elsewhere. Add `--road-candidates` to restrict sampling to road block families, as used for A01 and A02.

Before training, verify that the graph covers every required checkpoint and that the final segment reaches the finish.

### Run the steps individually

Use the commands below to debug individual stages. For a different track, update the GBX path and output directory.

```sh
GAME="$HOME/Library/TrackManiaMacOS/games/tmnf/prefix/drive_c/Program Files (x86)/TmNationsForever"
TRACK_DIR=data/tracks/A01-rebuild

docker run --rm -v "$GAME:/game:ro" -v "$PWD:/project" -v tmnf-assets-cache:/cache \
  --entrypoint python3 tmnf-extractor:1.0 /project/map_processing/inventory.py \
  /game/GameData/Tracks/Campaigns/Nations/White/A01-Race.Challenge.Gbx \
  --packs /game/Packs --cache /cache/game --output "/project/$TRACK_DIR"

python -m map_processing.enrich_geometry "$TRACK_DIR/geometry_direct.npz" --output "$TRACK_DIR/geometry_enriched.npz"
python -m map_processing.waypoints "$TRACK_DIR"
python -m map_processing.surface_sampling "$TRACK_DIR/geometry_enriched.npz" --spacing 2 --road-candidates
python -m map_processing.connectivity "$TRACK_DIR"
python -m map_processing.surface_quality "$TRACK_DIR"
python -m map_processing.surface_quality "$TRACK_DIR" --classify
python -m map_processing.forward_jumps "$TRACK_DIR"
python -m map_processing.distance_field "$TRACK_DIR"
python -m map_processing.segment_compiler "$TRACK_DIR" --length 16
python -m reward_system.reward_compiler "$TRACK_DIR"
```

`distance_field` writes `gate_distance_field.npz` for the segment compiler. The `--classify` step reads `surface_quality_report.json`. To inspect surface portals after classification, run `python -m map_processing.surface_portals "$TRACK_DIR"`.

A01 and A02 use `--road-candidates` during surface sampling.
This restricts navigation samples to the block families shown under **Road Candidates** in the viewer. After changing this option, rerun the steps from sampling through reward compilation.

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

## Training

Open A01-Race in TMNF and leave the race active. Python controls the car during training. For a different prepared map, load the matching track in the game and pass its folder name to `./train new`.

```sh
python -m tools.run_agent smoke --steps 1250 --speed 20
./train new 20 A01
```

New runs save checkpoints, metrics and trajectories under `runs/`. One generation collects ten attempts before updating the policy.

### Resume training

```sh
./train continue 5 A01
./train resume "runs/RUN-DIRECTORY" 5
```

To train from the race start to a confirmed checkpoint, branch from the latest full-race checkpoint:

```bash
./train section 50 A01 --end CP1
./train section 50 A01 --end CP1 --resume
```

The section run inherits the policy and reward references. A successful section ends at the checkpoint and prints its crossing time and vehicle speed. Use normal `continue` for full races.

To save restorable simulation states at the checkpoint selected by `--end`, add `--capture`:

```bash
./train section 10 A01 --end CP1 --resume --capture
```

Each confirmed crossing with a valid split writes a snapshot under the generation's `cp1-states/` directory for CP1, `cp2-states/` for CP2, and so on. The NPZ stores raw TMInterface bytes, the observation and JSON metadata with episode state and crossing measurements.

To train from a checkpoint to the finish, use the latest section policy ending at that checkpoint:

```bash
./train section 50 A01 --start CP1 --end finish
./train section 50 A01 --start CP1 --end finish --resume
```

The new section run collects twelve moving starts using the frozen source policy, then restores a randomly selected start before each training attempt. Starting states remain in the run for resume. Timing and crossing history start at their saved values, while the rollout collects rewards from the restored checkpoint onward.

`continue` selects the run for the track by the save time of its latest checkpoint. For a run without checkpoints, it uses the configuration file timestamp. Use `resume` with a specific run directory to choose between runs on the same track.

Both commands restore the weights, optimizer, random number generator state, and step count from the last completed generation. The example adds five generations to the selected run. If you press Ctrl+C, records from the unfinished generation go into `interrupted/`. Resuming repeats that generation from its starting checkpoint.

### Save and drive with a model

Save a completed generation as a named model. Open the matching track in TMNF to drive it with the frozen policy.

```sh
./train save-model runs/RUN-DIRECTORY 20 my-model
./train drive my-model A01 --attempts 5 --sample-actions
```

### View training trajectories

The trainer records positions, race times, generation numbers, and episode outcomes in `trajectories.csv`. Open the viewer in a separate terminal after the first generation finishes. Restart the viewer to load newly completed generations.

```sh
python -m tools.view_trajectories "runs/RUN-DIRECTORY/trajectories.csv" --track-dir data/tracks/A01
python -m tools.view_trajectories "runs/RUN-DIRECTORY/trajectories.csv" --track-dir data/tracks/A01 --at-seconds 4 --snapshot "runs/RUN-DIRECTORY/ghosts.png"
```

Select **Play** for synchronized playback. **Speed** starts at 10×. Use **Time (s)** to scrub and **Generation** to select the ten attempts driven with the same policy weights. Older files with a `rollout` column group episodes by their starting rollout.

Playback advances automatically to the next generation. **All generations** shows all attempts aligned by race time and colored by generation. The camera follows active cars. Trail markers fade after 0.5 seconds of simulation.

## Training behavior

The agent selects one of nine driving actions every 100 ms of simulation. New runs started from scratch use 110 inputs. The next mandatory checkpoint contributes its center in the car frame, signed distance along the route, and three opening extents measured left, right, and up from its center. Extents are estimated from the prepared geometry and are zero when unavailable. Road preview samples eight centerline points in the car frame, each with a validity bit. Four distances are fixed at 5, 10, 20, and 40 m. The other four use the greater of 55, 75, 100, or 130 m and the horizontal speed multiplied by 0.6, 0.9, 1.2, or 1.6 seconds, respectively. Each point also includes signed horizontal curvature, left and right road widths, and a shared surface geometry validity bit. The current cross-section provides signed distances from the car to both road edges, with a validity bit for supported cross-sections. The model also receives local angular velocity and the four wheel contact signals.

Each new run gets a timestamped directory under `runs/`. The trainer collects ten attempts per generation with fixed weights, then updates the model with PPO and saves `generations/<number>/ppo.zip`. It exports positions and metrics to `trajectories.csv` and `monitor.csv`. PPO uses a discount factor of 1. Episode outcomes include `finish`, `off_track`, `overturned`, `stuck`, and `time_limit`. The 120-second limit truncates the episode. Failed or timed-out attempts incur a 25-point penalty.

A car is marked `stuck` after five seconds of simulation on the ground without a new progress record or at least 2 m of movement. Going airborne or respawning resets the timer.

The environment uses wheel contacts for episode termination. Resuming restores the observation settings stored in the run. New runs created with `--init-from` use the source checkpoint’s observation layout.

During track learning, each confirmed checkpoint gives its fixed reward and collects the first ten crossing times measured from the start. The fastest of those ten becomes the checkpoint's fixed reference for timing rewards at two points per second, with a penalty capped at ten points. Training switches to speed rewards between generations once two consecutive 50-attempt blocks each contain at least 30 valid finishes and enough complete split records are available. This phase uses new references from the fastest qualifying lap among the last 50 valid finishes and enables timing rewards for virtual splits and the finish. Each generation stores the pace state in `pace-state.json` and splits and reward breakdowns in `pace-results.json`. Use `--speed-rewards` when resuming to request the switch manually. Speed training uses a learning rate of 0.00005. It drops to 0.000025 after three consecutive 50-generation speed blocks each finish at least 80% of their attempts and the three mean finish times span less than 50 ms.

The environment records a valid finish from the final checkpoint callback. Subsequent attempts normally restore the saved starting state through the simulation callback. Near the final block, the off-track detector gives the game time to confirm the finish.

A fall is confirmed when the car drops below the lowest drivable geometry or stays on the ground away from drivable samples for at least one second after a sufficient drop. At track height, the attempt ends after one second of ground contact outside the reachable segment footprint. The footprint has 2 m of edge tolerance and 5 m of protection near the start. Normal airborne driving or returning to the footprint resets off-track timing.

An overturn ends the attempt after 1.5 seconds of simulation upside down below 7.2 km/h.

## Project layout

| Path | Contents |
| --- | --- |
| `map_processing/` | Track extraction, road and jump analysis, navigation graphs and 3D viewer |
| `race_environment/` and `trackmania_env.py` | Race state, observations, termination and Gymnasium environment |
| `reward_system/` | Progress rewards, timing and virtual checkpoints |
| `training/` | PPO, generation collection, training phases, evaluation and run management |
| `tools/` | Command-line entry points, diagnostics, model driving and trajectory playback |
| `integrations/tminterface/` | Python_Link patches for game integration |
| `data/tracks/` | Prepared track geometry and navigation data |
| `tests/` | Automated tests |

Generated runs, saved models, the virtual environment and local archives stay in ignored directories. See the [changelog](CHANGELOG.md) for implementation history and the [experiment log](docs/experiments.md) for training configurations, results and known gaps.

### Training internals

- `tools/run_agent.py` handles the `./train` command line.
- `training/runner.py` coordinates generations. `training/collection.py` runs attempts and records race and sensor data.
- `training/algorithms/ppo.py` owns PPO action selection during training, rollout collection, updates and checkpoint I/O.
- `training/phases.py` handles timing references and decides when to change training phases.
- `training/run_store.py` manages run configuration and committed logs. `training/sections.py` handles section runs and saved starts.
- `training/records.py` handles in-game records and replays. `training/evaluation.py` archives checkpoints and drives frozen models.

New run configurations record the algorithm. Older runs default to PPO, and existing PPO archives can still be driven by name.

### Race environment and map processing

- `trackmania_env.py` coordinates TMInterface callbacks, race state and the Gymnasium API.
- `race_environment/observations.py` defines sensor options, column names and observation encoding. `race_environment/telemetry.py` reads shared facts from simulation snapshots.
- `race_environment/detectors.py` tracks impacts, falls and stalled attempts. `race_environment/snapshots.py` handles checkpoint capture and restoration.
- `map_processing/segment_compiler.py` cuts the driving surface into bands, merges pieces, connects segments and exports the graph and mesh.
- `map_processing/forward_jumps.py` simulates candidate jumps, validates landings and explores reachable surfaces. The track viewer uses `map_processing/visualization.py` for mesh construction and layer visibility.

## Authors

- Kenan Abadžić ([KenanTacta](https://github.com/KenanTacta))
- Adnan Ćorović ([acorovic1](https://github.com/acorovic1))
- Harun Mioč ([harunmioc](https://github.com/harunmioc))
- Alem Muratović ([amuratovic2](https://github.com/amuratovic2))
