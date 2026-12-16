# TrackMania RL changelog

Project history in chronological order. The earliest entries are grouped by period because individual change dates are uncertain. Training results are included where they explain a subsequent project change.

## 28–29 November 2026 · Early training and track geometry

- Added a TMInterface environment for stepping the simulation, sending driving inputs, reading telemetry, and restarting attempts.
- Prepared A01, A02, and A03 from map geometry. Built navigation samples, connected road surfaces, a segment graph, and progress rewards.
- Iterated on horizontal obstacle probes and ground probes. Configured horizontal probes to return their maximum reading when their first hit is drivable road, so a ramp does not look like a wall.
- Added wall penalties based on speed lost during impact and a separate penalty for sustained scraping. This made leaning on a wall through a turn less rewarding.
- Added telemetry and trajectory visualizations with a full-map view.

## 29–30 November 2026 · Timing rewards and training workflow

- Separated track learning from speed-focused training. Track learning rewards progress and confirmed checkpoints. Speed training adds timing rewards at virtual splits and the finish and reduces the fixed finish bonus.
- Generated virtual checkpoints from prepared routes. Favored straight or gentle sections with room before sharp turns, kept at least 200 m between timing points, and avoided the area around jumps.
- Made speed timing cumulative from the start at each split. This rewards the time carried forward from earlier decisions.
- Standardized PPO training on ten attempts per generation, with one update after the batch. Saved model and optimizer state, random number generator state, trajectories, and reward breakdowns at generation boundaries.
- Added per-attempt split rewards to the terminal output. Saved replays with readable map names and allowed a genuine in-game finish for a new local map record.
- Added recovery for the results screen and map reload after records. Added a guard that skips a model update when every attempt remains stationary despite throttle commands.
- Simplified the command line with `train new`, `continue`, `resume`, and `drive`. Standardized user-facing repository text in English.

## 30 November–2 December 2026 · Road guidance and observation data

- Built road guidance from the prepared navigation graph and fitted centerline. Used on-route segments to keep the line inside the roadway, including the A02 dirt bends. Fixed gaps in the sampled start surface.
- Rebuilt A01 with 2 m navigation sampling and connected launch and landing platforms. Kept the centerline aligned with the ramp and used generic jump connections for future road previews and segment tracking.
- Extended localization and timing checks for airborne cars and expanded the segment search after missed updates. Widened virtual timing gates to the connected road cross-section so wide driving lines can register a split.
- Added manual telemetry capture and optional per-step training logs for policy inputs, actions, wheel contacts, and trajectories.
- Expanded the default observation layout from 38 to 103 inputs. Added local angular velocity, wheel contacts, eight local 3D road preview points, curvature and road widths, and current-car distances to both road edges. Used fixed near samples and speed-dependent far samples. Retained old layouts for compatible checkpoint playback and resume.
- Added seven inputs for the next mandatory checkpoint, bringing the default to 110. The opening center is in the car frame, its signed distance is measured along the route, and left, right, and upper extents are estimated from the map mesh. The target advances when the game confirms the crossing.
- Set GAE lambda to 0.98 in speed mode so earlier actions retain more credit for later rewards. Delayed automatic fine-tuning until three stable 50-generation speed blocks meet the plateau rule.
- Reduced automatic entry into speed mode to 30 valid finishes in each of two consecutive 50-attempt blocks. Kept the requirement for ten complete timing records and the separate 80% rule for fine-tuning.
- Increased the impact penalty to one point per 10 km/h lost, with no cap. Kept the scraping penalty at two points per second after 200 ms of contact.

## 2 December 2026 · A01 section training

- Archived eight superseded A01 runs and 173 replay files. Kept the active run and three distinct fast replay times for each of A01, A02, and A03 in the game folder.
- Added section training from race start to a selected mandatory checkpoint. A section run starts with weights from the latest full-race run, preserves its reward references, and reports crossing time and speed. Full-race continuation selects full-race runs.
- Added `--capture` to save the TMInterface state, policy observation, and Python episode state at the selected checkpoint before reset.
- Added checkpoint-to-finish training. The command collects twelve moving starts with a frozen source policy and restores one at the start of each attempt. The race clock, checkpoint history, and route tracking are restored. PPO receives only rewards earned after the restored start.
- Used start → CP1 training to improve the corner before the ramp, then trained CP1 → finish to improve the approach, ring crossing, landing, and final platform.
- Branched a new full-race run from the second section's generation 100 weights. The full-race run reached 24.870 s by generation 79.

## 3 December 2026 · Full-race fine-tuning

- Reviewed the first 132 generations of the new full-race run. Typical finish times improved across the run, while the fastest times were nearly flat in the latest 30 generations.
- Prepared the next full-race continuation at a lower PPO learning rate of 0.000025 using `--speed-learning-rate`. The override applies to the invocation that supplies it.

## 3 December 2026 · Training code structure

- Moved generation orchestration, race collection, reward phases, section training, run storage and model evaluation into the `training` package.
- Isolated PPO rollout and update logic in `training/algorithms/ppo.py`. New runs record the algorithm and legacy runs default to PPO.

## 3 December 2026 · Environment and map processing structure

- Extracted sensor encoding, episode detectors and checkpoint snapshots from `TrackmaniaEnv`, and centralized observation flags and shared telemetry reads.
- Separated track-record finish handling from the environment step. Preserved the callback order for finishing, rewinding and waiting for a new countdown.
- Split segment compilation and jump exploration into stages and shared track mesh and layer visibility helpers between visualizers.

## 11–14 December 2026 · Track tools and repository documentation

- Added `./prepare-track` to run extraction and processing from a source GBX through graph and reward compilation. The command stages outputs and publishes a new track directory after the pipeline succeeds. Verified the full pipeline with A01.
- Merged the debug layers into `map_processing.view_track` and removed the separate debug command. The unified viewer opens geometry-only outputs and adds layers as their data becomes available.
- Removed the superseded A01 road-candidate export, unused generated reports and the archived A01 training directories. Preserved the prepared A01–A03 datasets and archived replays.
- Updated the README with a quick start, command reference and setup requirements. Reconstructed the surviving A01, A02 and A03 training history in the [experiment log](docs/experiments.md).

## Open follow-ups

- The cumulative timing calculation bypasses the configured negative floor. With a 25.150 s reference, a slow finish can earn less than an attempt that fails after CP2. Applying the floor consistently and trying a fixed reference closer to the median were discussed and are pending.
- Evaluate how much of the speed gained through section training survives further full-race training, especially from the ring to the finish.
