# Learning Dispatch and Redeployment for Karachi EMS

Implementation of the project in *Karachi_EMS_RL_Scope_MDP.docx*: a discrete-event
ambulance simulator on a road network of Karachi, a semi-MDP environment, two RL methods
(Masked Double DQN and Masked PPO), a Rainbow-lite ablation, evaluation, and an
animated map of a test day.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`osmnx` is only needed to build the real Karachi network; `rasterio` only if you use a
WorldPop raster.

## Quick start (synthetic test network, runs offline)

```bash
python scripts/prepare_data.py --out data/synthetic                     # Stage 1, about 2 s
python -m pytest -q                                                     # simulator and agent tests
python scripts/train.py --algo ppo --out runs/ppo_s0                    # Stage 6
python scripts/train.py --algo dqn --out runs/dqn_s0
python scripts/evaluate.py --policy DQN=runs/dqn_s0/best.pt PPO=runs/ppo_s0/best.pt \
    --days 30 --log-days 0 --out runs/eval                              # Stage 8
python scripts/animate.py --log runs/eval/eventlog_PPO_normal_day0.json \
    --html runs/viz/ppo_day0.html --video runs/viz/ppo_morning.mp4      # Stage 9
```

## Automated experiment (recommended)

One command runs the whole experiment and makes every decision on validation days only:

```bash
python scripts/pipeline.py --data data/synthetic --out runs/pipeline
python scripts/pipeline.py --data data/karachi --config config/karachi.yaml --out runs/karachi
python scripts/pipeline.py --quick --out runs/quick_test      # tiny settings: checks the chain in ~15 min
```

| Stage | What it does | Output |
|---|---|---|
| A. pilot | One long run per method (default 1,000 days, validated every 20 days on 10 days) | `pilot/` |
| B. budget | Finds where each validation curve flattens (never improves by more than 0.2 min afterwards). Budget = the later of the two x 1.25, rounded up. Warns if a method was still improving | `state.json` |
| C. tune | Random search: 14 configurations per method (the first is the current defaults), half the budget, seed 0. Score = mean validation response time over the last 3 checks | `tuning_results.csv` |
| D. confirm | Top 3 per method re-run with seeds 0, 1, 2; lowest mean score wins | `confirm_results.csv`, `chosen.yaml` |
| E. final | Tuned settings, full budget, seeds 0, 1, 2, for DQN and PPO, plus the four Rainbow-lite variants using the tuned DQN settings | `final/` |
| F. evaluate | Every final checkpoint on 30 test days x 4 scenarios (ablation: normal only); results aggregated over seeds; paired DQN vs PPO comparison on the same days | `final_summary.csv`, `final_paired_dqn_vs_ppo.csv`, `eval_per_day_all.csv` |
| F2. sensitivity | Traffic-multiplier sensitivity, no retraining. The final DQN and PPO checkpoints are re-evaluated with congestion weaker or stronger than assumed: alpha' = 1 - scale x (1 - alpha), scales 0 (no congestion), 0.5 and 1.5. Scale 1 reuses stage F. Reports response times at each scale and whether the DQN-vs-PPO difference keeps its direction | `sensitivity_summary.csv`, `sensitivity_paired_dqn_vs_ppo.csv`, `sensitivity.png` |
| G. animate | Map and video of test day 0 for each method's best seed | `viz/` |
| H. report | `REPORT.md` explaining every decision, with tables and plots | `REPORT.md`, `*_curves*.png` |

All settings (pilot length, plateau tolerance, search space, seeds, scenarios) are in `config/pipeline.yaml`.

* **Resumable.** Finished jobs leave a `DONE` marker and are skipped. Decisions are kept in `state.json`. After an interruption, run the same command again. If you change `pipeline.yaml`, use a new `--out` folder; otherwise old finished jobs are reused.
* **Parallel.** `workers` jobs run at once, one CPU thread each. Set it to the number of CPU cores.
* **Traffic sensitivity by hand:** `python scripts/evaluate.py --policy DQN=... PPO=... --scenarios normal --traffic-scale 1.5`. Matrices for each scale are cached as `matrices_traffic<scale>.npz` in the data folder; `matrices.npz` is never replaced. A cached matrix file is rebuilt automatically if the speeds or multipliers in the config no longer match it.
* **Partial runs.** `--stages tune confirm` runs only those stages. `--budget 600` skips the pilot and uses 600 training days.
* **Rough time with the defaults, synthetic network, 4 cores:** about 5-6 hours. Most of it is the final DQN and ablation runs. The real Karachi network is larger, so expect several times longer. Use `--quick` first to check everything works on your machine.

## Manual alternative

`bash run_all.sh` runs the full experiment with fixed settings (no pilot or tuning): both methods over three seeds, the
Rainbow-lite ablation, evaluation, learning curves and animations.

The synthetic network is a perturbed grid laid over Karachi's area with population
centres placed at real neighbourhoods. Its roads do **not** match real streets. It exists
so the whole pipeline can be developed and tested without internet.

## Real Karachi network (needs internet once)

```bash
python scripts/prepare_data.py --config config/karachi.yaml --out data/karachi
DATA=data/karachi CONFIG=config/karachi.yaml bash run_all.sh
```

Stage 1 downloads the drive network (tertiary roads and above) with OSMnx, merges nearby
intersections, takes ambulance stations and hospitals from OSM (topping stations up with
demand-weighted k-means if OSM has too few), builds the H3 resolution-7 cells and
precomputes the 24 hourly travel-time matrices. Everything is saved in the data folder
with the download date; later stages only read those files.

* **Check the data before training:** `python scripts/check_data.py --data data/karachi`. It prints a summary and warnings, lists the hospitals kept, and saves `data/karachi/check_map.png` (roads, stations, hospitals, demand per cell).
* **Stations:** taken from OSM features tagged `emergency=ambulance_station` (current tag) or `amenity=ambulance_station` (older tag), with duplicates within 100 m merged. With `n_stations: all` (the Karachi default) every station found is used, and `min_stations` can add placed sites to fill coverage gaps. With a number instead: if OSM has more, the ones that best serve demand are kept (greedy p-median). If it has fewer, all are kept and new sites are added where demand is served worst. Each station's name and source (`osm` or `placed`) is listed in `meta.json`.
* **Hospitals** (`hospital_mode` in `config/karachi.yaml`):
  * `emergency_only` (the Karachi default): only `amenity=hospital` with `emergency=yes`. They take all patients.
  * `filtered`: `emergency=yes` first, then the largest other hospitals up to `max_hospitals`.
  * `all`: every feature. Not recommended, because OSM tags many small clinics as hospitals.

  Features within 200 m of each other are merged as duplicates. `hospital_include_names`, `hospital_exclude_names` (case-insensitive name matching) and `extra_hospitals` (coordinates) correct OSM's incomplete `emergency=yes` tags; `check_data.py` reports what each pattern matched.
* **Population:** set `worldpop_tif` to a WorldPop people-per-pixel raster, for example `pak_ppp_2020_constrained.tif` from https://worldpop-public-data.soton.ac.uk/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/PAK/ (about 32 MB). Every pixel's population is added to the H3 cell that contains it, and calls are then spread by population share. This needs `pip install rasterio`. Only the shares matter, so the UN-adjusted file gives the same result.
* Changing speeds or the hourly multipliers: `python scripts/prepare_data.py --config ... --out data/karachi --matrices-only` (no new download).
* Population: set `data.worldpop_tif` to a WorldPop GeoTIFF; otherwise road-node density is used as a proxy.
* `config/karachi.yaml` has **placeholder** fleet size and call volume. Calibrate them before reporting results.

## How the code maps to the document

| Document | Code |
|---|---|
| Stage 1, Sections 9 and 14 (network, H3 cells, hourly travel times, closures) | `ems/network.py`, `scripts/prepare_data.py` |
| Stage 2, Section 14 (Poisson calls, closures, service times, scenarios, common random numbers) | `ems/generators.py` |
| Stage 3, Sections 10-11 (events, fixed rules, re-routing, event log) | `ems/simulator.py` |
| Stage 4, Sections 12-13 and 15 (observation, masks, rewards, coverage shaping, truncation) | `ems/env.py` |
| Stage 5, Section 16 (shared trunk + two heads, Double DQN target, variable-discount GAE) | `ems/agents/` |
| Rainbow-lite switches (dueling, PER, n-step) | `ems/agents/dqn.py`, `--dueling --per --n-step` |
| Stages 6-8 | `scripts/train.py`, `scripts/evaluate.py`, `scripts/plot_training.py`; automated in `scripts/pipeline.py` |
| Stage 9 (animated map) | `ems/viz.py`, `scripts/animate.py` |
| All parameters (Section 19) | `config/default.yaml` |

Details worth knowing:

* **Decision epochs.** The episode is a day. It is truncated at the first decision at or after 24:00, so the last transition bootstraps from a real decision state rather than ending.
* **Rewards.** The dispatch reward uses the predicted travel time and is paid at dispatch. Penalties for queued calls are added to the transition during which the call is served. Coverage shaping counts relocating ambulances at their destination station.
* **Travel times.** These come from the precomputed matrices when no closures are active. Every dispatch runs one reverse Dijkstra from the call, so ambulances in motion are timed from their true node. While closures are active, rows are cached by (hour, closure set).
* **The `RULE` policy** (`--policy RULE=rule`: nearest ambulance, return to home station) exists only to test the simulator. It is not a reported baseline.

## Outputs

| File | Content |
|---|---|
| `runs/<run>/train_log.csv` | One row per training day: return, response time, queued calls, action behaviour, and algorithm diagnostics averaged over that day's updates (see below) |
| `runs/<run>/val_log.csv` | Greedy policy on validation days every `val_every_days`: all evaluation metrics plus action behaviour |
| `runs/<run>/tb/` | TensorBoard logs, with `--tensorboard` (`pip install tensorboard`; view with `tensorboard --logdir runs`) |
| `runs/learning_curves.png`, `runs/learning_curves_diagnostics.png` | From `scripts/plot_training.py` |
| `runs/<run>/best.pt`, `last.pt` | Checkpoints (best = lowest validation mean response time) |
| `runs/eval/per_day.csv` | Every metric for every policy, scenario and test day |
| `runs/eval/summary.csv` | Mean and 95% confidence interval per metric |
| `runs/eval/paired.csv` | Paired difference between the first two policies, with paired t-test |
| `runs/eval/eventlog_*.json` | Full event logs for the animation |
| `runs/viz/*.html` | Interactive map: play/pause, speed, time slider, live counters. Leaflet is embedded, so it opens offline; the OSM basemap needs internet |
| `runs/viz/*.mp4` | Video of a time window, for slides |

## Training diagnostics

| Group | Columns in `train_log.csv` |
|---|---|
| Performance | `return`, `mean_rt_all`, `within_target_all`, `queued_calls`, `epsilon` (DQN), `seconds` |
| Action behaviour | `n_dispatch`, `n_redeploy`, `share_dispatch_nearest`, `share_redeploy_home`, `share_redeploy_nearest`, `n_redirects` (relocating ambulances diverted to a call) |
| DQN (mean over the day's gradient steps) | `n_updates`, `td_loss`, `mean_q`, `mean_abs_td`, `grad_norm` |
| PPO (mean over updates that finished that day; blank on days without one) | `n_updates`, `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_frac`, `explained_var`, `grad_norm` |

What to watch:
* **`share_dispatch_nearest`** should rise quickly. If it stays near 0.5, the dispatch head is not learning.
* **DQN:** `mean_q` should settle, not drift steadily. A steady drift usually means the target network is copied too often or the learning rate is too high.
* **PPO:** `approx_kl` usually sits around 0.01-0.02 per update, with `clip_frac` below about 0.3. `explained_var` should rise towards 1 as the value function learns.
* **`grad_norm`:** values stuck at the clipping limit (`grad_clip`) mean updates are being cut every step.

The same action-behaviour columns appear in `evaluate.py`'s `per_day.csv` and `summary.csv`.

## Demo run included in `runs/`

This is a short run on the **synthetic** network, to show the pipeline works from end to end. It is not a result for the report.

| Run | Settings |
|---|---|
| `runs/demo_ppo` | Masked PPO, 400 training days, seed 0 |
| `runs/demo_dqn` | Masked Double DQN, 150 training days, seed 0 (lr 1e-4, target update 500, epsilon decay 30k steps; now the defaults) |
| `runs/demo_eval` | 30 held-out test days x 4 scenarios, same days for both |
| `runs/demo_viz` | Animated maps of test day 0 (normal and high-closure) and an MP4 of 07:00-10:00 |

Mean response time in minutes, with the 95% CI half-width, over 30 test days:

| Scenario | DQN | PPO |
|---|---|---|
| normal | 10.8 ± 0.3 | 9.9 ± 0.2 |
| high_closure | 10.8 ± 0.2 | 10.0 ± 0.3 |
| surge | 14.5 ± 1.4 | 13.2 ± 1.1 |
| reduced_fleet | 18.4 ± 1.4 | 17.5 ± 1.6 |

The two methods had **unequal training budgets** (PPO 400 days, DQN 150) and one seed each, so this table does not compare the methods. For the report, train both with the same budget over several seeds (`run_all.sh`).

The demo runs were trained before the extra diagnostics were added, so their `train_log.csv` has only the performance columns (plus `loss_or_entropy`).

DQN tuning note: with lr 3e-4 and a target-network copy every 2,000 steps, DQN had not learned to send the nearest ambulance reliably after 200 days (validation mean response time about 13-14 min). With lr 1e-4 and a copy every 500 steps it reached about 10.8 min in 150 days. The defaults now use the second setting.

## Notes

* Training speed on a laptop CPU, synthetic network (20 ambulances, ~260 calls/day): PPO about 1 s per simulated day, DQN about 3 s per day (one gradient step per decision). The real Karachi network is larger, so expect it to be slower.
* The default training budget (300 days) is a starting point. Increase it, and tune DQN's exploration schedule and target-update period, using the validation curves.
* Set `EMS_THREADS` to control the number of PyTorch threads per run (default 1, so several runs can train in parallel).
* Leaflet (BSD-2-Clause) is vendored in `ems/viz_assets/` with its licence.
