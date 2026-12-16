# Training experiments

This log reconstructs the training history from the surviving local records. The prepared maps are A01-Race, A02-Race and A03-Race. The [changelog](../CHANGELOG.md) records implementation changes, and the [README](../README.md#training) explains how to run the current trainer.

## Training method

The project trained PPO policies in TMNF through TMInterface. In the surviving configurations, the seed is 0 and the requested simulation speed is 20×. Early runs used five attempts per generation. Later runs generally used ten, followed by a PPO update and a saved checkpoint. The attempt counts below come from the logs because a configured batch size can differ from the recorded population.

Track-learning runs rewarded progress and confirmed checkpoints. Speed-focused runs added timing rewards using recorded splits and, where configured, virtual checkpoints. Over the course of the project, the inputs changed from route guidance and probes to centerline geometry, road edges, wheel contacts and next-checkpoint geometry. Historical configurations and weights match the code and prepared map available at the time.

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

Only the 0.000025 branch has logs beyond generation 700. In generations 701–1100 it finished 3,553 of 4,000 attempts, with a best of 19.180 s and a median of 21.020 s. The saved final checkpoints also differ in GAE lambda (0.95 and 0.98, respectively), so the full-branch results do not isolate learning rate.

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
- The local archive still contains older geometry, an early A01 live tracking log and game replays. The eight superseded A01 training directories listed in the changelog were subsequently deleted. Their individual settings, attempt counts and results cannot be reconstructed from the available monitor logs. The surviving replays do not establish those training settings.
- Historical notes record geometry and observation experiments, including the switch to 2 m A01 sampling and adding road preview and checkpoint guidance. Exact command history and intermediate parameter changes are incomplete. Run IDs and checkpoint paths identify the evidence that is still available.

## Recording a new experiment

Record the date, track and prepared data revision, the exact command, and the reason for the experiment. Include the seed, observation and reward settings, learning rate, any source checkpoint, generations completed and paths to the local logs. Report the number of finishes out of all attempts, median and best finish times, and the evaluation mode and seeds. Record what changed as a result or which question remains open. Keep raw logs, weights and replays in the ignored local output directories.
