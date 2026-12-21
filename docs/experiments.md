# Training experiments

This log reconstructs the training history from local runs, checkpoints and contemporaneous development notes. The prepared maps are A01-Race, A02-Race and A03-Race. The [changelog](../CHANGELOG.md) records implementation changes, and the [README](../README.md#training) explains how to run the current trainer.

## Training method

The project trained PPO policies in TMNF through TMInterface. In the surviving configurations, the seed is 0 and the requested simulation speed is 20×. The first A01 prototypes collected a fixed number of simulation steps. The team then moved to ten complete attempts per update on A01, tried five on A02 and early A03, and later standardized on ten. The attempt counts below come from the logs because settings could change within a run.

Track-learning runs rewarded progress and confirmed checkpoints. Speed-focused runs added timing rewards using recorded splits and, where configured, virtual checkpoints. Over the course of the project, the inputs changed from route guidance and probes to centerline geometry, road edges, wheel contacts and next-checkpoint geometry. Historical configurations and weights match the code and prepared map available at the time.

## Development timeline

| Period | Changes and motivation |
| --- | --- |
| 28 November, first A01 prototypes | Verified PPO in the live game with 42 inputs and nine actions. The first trial ran for 10,240 steps. A follow-up added reset after a fall, and subsequent development added a separate cutoff for an overturned car. Recording trajectories exposed wasted time in attempts that sat against a wall until the timeout. |
| 28 November, A01 reward and observation changes | Switched from updates after a fixed number of steps to ten attempts per generation. Introduced a five-second stuck detector, 16 m segments to give earlier progress feedback, and three inputs for the direction of the route, bringing the observation size to 45. In the second dated run, the model learned to reach the ramp but often approached too slowly or missed checkpoints. Continued from generation 60 with a 10-point checkpoint bonus, a timing comparison initially based on the first crossing, and improved detection of a car stranded outside the track footprint. After early finishes exposed a restart problem, the trainer began restoring the saved starting state. |
| 29 November, A02 and first A03 transfer | Tried five attempts per generation. Compared two A02 setups with route guidance, adding a forward-surface input in the second to distinguish useful road ahead from an obstacle or unknown geometry. Transferred the second run's generation 144 weights to A03 to see how an already trained policy adapted to another map. |
| 29–30 November, A03 observation and reward iterations | Started a new A03 model with compact observations, removing the forward-surface input and some ground probes. Horizontal obstacle probes treated hits on drivable surfaces as clear, so an uphill road or ramp would not look like a wall. When reliable finishes still varied substantially in time, the team strengthened timing rewards and began separating track learning from speed training. Virtual checkpoints were introduced to measure and reward time differences between the game's mandatory checkpoints. In the run started late on 29 November, the logs contain five attempts per generation through generation 1032 and ten starting at 1033. |
| 30 November, A03 centerline and fine-tuning | Introduced centerline guidance and revised probes, then used virtual crossings and cumulative timing from the start to credit time carried forward from earlier parts of the route. The trainer entered speed mode after generation 45. As improvement slowed, two continuations from generation 600 tested smaller updates. The notes also record a repair to make virtual gates span the connected roadway after some wide driving lines missed their timing rewards. |
| 30 November–1 December, return to A01 | A direct drive with an A03 policy on A01 hit a wall in the observed trial. Started a fresh A01 run with extended centerline guidance after rebuilding 2 m map sampling and improving jump connections. Used telemetry to check road guidance and segment tracking in the air. The run entered speed mode after generation 91 with a 38.120 s reference and later finished in 25.580 s. |
| 1–2 December, A01 preview and checkpoint inputs | Frequent wall contact in the corner before CP1 motivated giving the model more information about the road ahead. Expanded the 38-input layout to 103 inputs with 3D preview points, curvature, road widths, angular velocity, wheel contacts and distances to the current road edges. In the 103-input trial, a saved analysis of generations 176–185 counted 92 of 100 attempts reaching practically full graph progress with only CP1 passed. Missing the CP2 ring motivated seven additional inputs describing the next mandatory checkpoint, bringing the layout to 110. |
| 2–3 December, A01 section training and final evaluation | Took weights from generation 450 of the new full-race run and trained start → CP1 to address the corner. Then trained CP1 → finish from restored moving starts to focus on approach, jump, ring crossing and landing. Transferred the resulting generation 100 weights into a new full-race run, selected a new speed reference and later lowered the learning rate. Evaluated saved checkpoints separately with deterministic and sampled actions. |

### Early A01 results recovered from the development notes

The dated rows below come from the monitor inventory captured immediately before the 2 December cleanup. The prototype milestones come from notes made while the corresponding logs were available.

| Run | Evidence recovered |
| --- | --- |
| `ppo-a01-first` | Eight complete episodes in the initial review, all timed out. The last of those episodes reached 29.85% graph progress. |
| `ppo-a01-fall-reset` | 51,200 simulation steps, up to 73.13% graph progress and no valid finish in the contemporary review. |
| `ppo-a01-ghost-demo`, `ppo-a01-ghosts` | Prototype runs used to build and inspect synchronized trajectory playback. The cleanup inventory reported no valid finish in either. |
| `a01-2026-11-28_20-07-28_724785` | 40 generations, 400 logged attempts and no valid finish. An intermediate review found 39 timeouts in the 40 attempts from generations 10–13. |
| `a01-2026-11-28_21-29-16_830036` | 110 generations, 15 finishes in 1,100 attempts, best 41.510 s. The first finish noted in a partial generation log was 53.680 s. The earliest finish confirmed in the completed generations reviewed at the time was 41.540 s in generation 72. |
| `a01-2026-11-29_02-42-02_356183` | 60 generations, 20 finishes in 300 attempts, best 44.160 s. The inventory preserves the outcome totals. |
| `a01-2026-12-02_10-02-34_766357` | In the 103-input trial, a sequence without a valid finish after an update led to a rollback to generation 69. The active run later reached 200 generations, with 637 finishes in 2,000 attempts and a best of 29.830 s in the cleanup inventory. Those totals describe the active history at cleanup. |

### Learning-rate and GAE changes within runs

Generation numbers refer to the checkpoint written after the update. Values come from PPO checkpoint metadata.

| Run | Recorded schedule |
| --- | --- |
| A03, 29 November, timing-reward run | Learning rate changed from 0.0003 to 0.0001 at generation 701. GAE λ remained 0.95. |
| A03, 30 November, centerline baseline | Learning rate was 0.0003 initially, 0.0001 from generation 46, and 0.00005 from generation 201. GAE λ remained 0.95. |
| A03 continuations from generation 600 | Generations 601–700 used 0.00005 and 0.000025 respectively, with GAE λ = 0.95 in both. The longer 0.000025 branch switched to GAE λ = 0.98 at generation 751. Saved optimizer state agrees with the branch learning rates at the start and end of the matched window. |
| A01, 30 November, extended guidance | Learning rate and GAE λ changed from 0.0003 and 0.95 to 0.00005 and 0.98 at generation 92. The learning rate fell to 0.000025 at generation 691. |
| A01, 2 December, 110-input full-race baseline | Speed training started after generation 142 with a 32.780 s reference. At generation 143 the learning rate and GAE λ changed from 0.0003 and 0.95 to 0.00005 and 0.98. |
| A01, 2 December, start → CP1 and CP1 → finish | The first section started at 0.00005 and moved to 0.000025 at generation 204. The second section used 0.000025. The section checkpoints use GAE λ = 0.98. |
| A01 after section training | Started at 0.0003 and GAE λ = 0.95. Speed training began after generation 10 with a 25.150 s reference and settings of 0.00005 and 0.98. The learning rate fell to 0.000025 at generation 133. |

## Recorded runs

Each ID identifies a directory under the local `runs/` folder. Generations come from saved PPO checkpoints. Outcomes and best times come from `monitor.csv`. Full-race results count rows marked as race finishes. Section runs report completion of their own target. CP1-to-finish times use the race clock restored at CP1. Statistics cover the logged run unless a narrower interval is specified.

| Track | Local run ID | Setup or change | Generations | Successful / logged | Fastest successful time |
| --- | --- | --- | ---: | ---: | ---: |
| A02 | `a02-2026-11-29_00-00-35_059530` | Route guidance with stuck reset | 118 | 375 / 590 | 19.310 s |
| A02 | `a02-2026-11-29_00-57-58_168589` | Route guidance plus forward-surface input | 170 | 610 / 850 | 19.740 s |
| A03 | `a03-2026-11-29_01-45-40_239662` | Transferred weights from generation 144 of the second A02 run | 140 | 588 / 700 | 22.060 s |
| A03 | `a03-2026-11-29_15-40-39_831801` | Compact inputs and road hits ignored by the obstacle probes | 1,070 | 4,306 / 5,350 | 19.480 s |
| A03 | `a03-2026-11-29_19-34-13_989986` | Compact route guidance and saved timing references | 1,162 | 4,387 / 6,460 | 19.400 s |
| A03 | `a03-2026-11-30_14-05-37_787294` | Revised probes and centerline guidance, speed phase after generation 45 | 600 | 4,723 / 6,000 | 19.530 s |
| A03 | `a03-g600-lr-5e-5` | Continued from the 600-generation baseline at a nominal 0.00005 learning rate | 700 | 5,586 / 7,000 | 19.530 s |
| A03 | `a03-g600-lr-2.5e-5` | Continued from the same baseline at a nominal 0.000025 learning rate | 1,100 | 9,151 / 11,000 | 19.180 s |
| A01 | `a01-2026-11-30_21-05-22_629227` | Compact inputs and extended road guidance, speed phase after generation 91 | 991 | 7,227 / 9,910 | 25.580 s |
| A01 | `a01-2026-12-02_13-03-29_854424` | Road preview, road edges and checkpoint guidance, speed phase after generation 142 | 450 | 2,926 / 4,500 | 25.890 s |
| A01 | `a01-2026-12-02_16-40-49_298413` | Start to CP1, initialized from the previous full-race run at generation 450 | 274 | 2,733 / 2,740 | 16.100 s to CP1 |
| A01 | `a01-2026-12-02_18-15-52_370231` | CP1 to finish, initialized from the CP1 policy at generation 274 | 100 | 476 / 1,000 | 25.120 s on the restored clock |
| A01 | `a01-2026-12-02_18-38-51_745113` | Full-race training from the CP1-to-finish policy at generation 100, speed phase after generation 10 | 222 | 1,715 / 2,220 | 24.850 s |

### A02 and transfer to A03

Both A02 trials used five attempts per generation. The second logged a higher overall finish rate and supplied the generation 144 checkpoint for the first A03 transfer run. Its fastest finish was 0.430 s slower than the first A02 trial. The runs had different lengths and this was a development comparison across training runs.

### A03 learning-rate branches

The two branches contain the same first 6,000 monitor rows as the baseline. Compare generations 601–700 to give each continuation the same 1,000-attempt window.

| Branch | Finishes / attempts, generations 601–700 | Fastest finish | Median finish |
| --- | ---: | ---: | ---: |
| 0.00005 | 863 / 1,000 | 19.530 s | 20.900 s |
| 0.000025 | 875 / 1,000 | 19.420 s | 20.930 s |

Only the 0.000025 branch has logs beyond generation 700. In generations 701–1100 it finished 3,553 of 4,000 attempts, with a best of 19.180 s and a median of 21.020 s. Both branches used the same GAE λ in the matched window. Further training in the longer branch included a change in GAE λ.

### A01 section training and evaluation

The start-to-CP1 run targeted the corner before the ramp. Its median successful crossing was 16.800 s. The CP1-to-finish run focused on the approach, ring crossing, landing and final platform. It restored moving starts captured at CP1 and inherited timing references from the source run. Full-race training then restarted from the finish-section policy with weights transferred into a new run, which set its own speed reference from a 25.150 s attempt.

| Evaluation | Checkpoint(s) | Finishes / attempts | Best finish | Median finish |
| --- | --- | ---: | ---: | ---: |
| Full-race test before section training | Full-race generation 450 | 23 / 30 | 27.510 s | 28.880 s |
| Full-race test of the first section policy | Start-to-CP1 generation 150 | 12 / 30 | 24.970 s | 30.285 s |
| Final run, selected checkpoints, deterministic | `weight-evaluation.jsonl` | 9 / 10 | 25.050 s (g78) | 25.330 s |
| Final run, selected checkpoints, sampled actions | `weight-evaluation.jsonl` | 95 / 120 | 24.890 s (g185) | 25.650 s |
| Final run, one deterministic attempt per checkpoint, seed 6000 | Generations 193–222 | 24 / 30 | 24.920 s (g220) | 25.225 s |

The first two rows come from `full-race-eval-g150-vs-g450.jsonl` in the start-to-CP1 run. The section policy achieved a faster single finish and completed fewer races in that comparison. The last row comes from `last30-deterministic-evaluation.jsonl` in the final full-race run. In that log, generation 222 finished in 24.990 s. The training best of 24.850 s is from a monitor row under training conditions. The final 50 training attempts yielded 45 finishes with a 25.620 s median.

## Evidence and gaps

- `config.json` records the prepared track, configured settings and any explicit source checkpoint or timing references. `monitor.csv` provides the attempt counts and times. `generations/*/ppo.zip` contains checkpoint metadata and weights. The evaluation JSONL files provide the separate policy evaluations above.
- The local archive contains older geometry, an early A01 live tracking log and 173 archived game replays. The eight superseded A01 training directories were subsequently deleted. Their recovered outcomes come from the contemporaneous reviews and pre-cleanup monitor inventory. Full episode histories, exact commands and some intermediate settings remain unavailable. The replays document individual drives.
- The relevant development conversations cover 28 November through 3 December. On 2 December, the pre-cleanup inventory captured the remaining generation counts, monitor row counts and finish times. The Git history was assembled later, so dates in this timeline follow the run identifiers and contemporaneous records.

## Recording a new experiment

Record the date, track and prepared data revision, the exact command, and the reason for the experiment. Include the seed, observation and reward settings, learning rate, any source checkpoint, generations completed and paths to the local logs. Report the number of finishes out of all attempts, median and best finish times, and the evaluation mode and seeds. Record what changed as a result or which question remains open. Keep raw logs, weights and replays in the ignored local output directories.
