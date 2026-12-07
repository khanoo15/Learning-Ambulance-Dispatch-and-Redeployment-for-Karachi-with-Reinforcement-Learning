#!/usr/bin/env bash
# Full experiment pipeline (Stages 1-9). Usage:
#   bash run_all.sh                         # synthetic test network
#   DATA=data/karachi CONFIG="config/karachi.yaml" bash run_all.sh   # real Karachi (needs internet once)
set -euo pipefail
DATA=${DATA:-data/synthetic}
CONFIG=${CONFIG:-}
SEEDS=${SEEDS:-"0 1 2"}
CFG_ARGS=""
[ -n "$CONFIG" ] && CFG_ARGS="--config $CONFIG"

# Stage 1 (runs once; skipped if the data folder already exists)
[ -f "$DATA/matrices.npz" ] || python scripts/prepare_data.py $CFG_ARGS --out "$DATA"

# Stage 6: both methods, several seeds
for s in $SEEDS; do
  python scripts/train.py --algo dqn --data "$DATA" $CFG_ARGS --seed "$s" --out "runs/dqn_s$s"
  python scripts/train.py --algo ppo --data "$DATA" $CFG_ARGS --seed "$s" --out "runs/ppo_s$s"
done

# Stage 7: Rainbow-lite ablation (Double DQN is always on)
for s in $SEEDS; do
  python scripts/train.py --algo dqn --dueling            --data "$DATA" $CFG_ARGS --seed "$s" --out "runs/dqn_dueling_s$s"
  python scripts/train.py --algo dqn --per                --data "$DATA" $CFG_ARGS --seed "$s" --out "runs/dqn_per_s$s"
  python scripts/train.py --algo dqn --n-step 3           --data "$DATA" $CFG_ARGS --seed "$s" --out "runs/dqn_nstep_s$s"
  python scripts/train.py --algo dqn --dueling --per --n-step 3 --data "$DATA" $CFG_ARGS --seed "$s" --out "runs/dqn_rainbowlite_s$s"
done

# Stage 8: evaluation on 30 held-out test days x 4 scenarios
python scripts/evaluate.py --data "$DATA" $CFG_ARGS --out runs/eval \
  --policy DQN=runs/dqn_s0/best.pt PPO=runs/ppo_s0/best.pt --days 30 --log-days 0
python scripts/evaluate.py --data "$DATA" $CFG_ARGS --out runs/eval_ablation --days 30 --log-days \
  --scenarios normal \
  --policy DQN=runs/dqn_s0/best.pt Dueling=runs/dqn_dueling_s0/best.pt PER=runs/dqn_per_s0/best.pt \
           NStep=runs/dqn_nstep_s0/best.pt RainbowLite=runs/dqn_rainbowlite_s0/best.pt
python scripts/plot_training.py runs/dqn_s0 runs/ppo_s0 --out runs/learning_curves.png

# Stage 9: graphical test simulation
python scripts/animate.py --data "$DATA" $CFG_ARGS --log runs/eval/eventlog_DQN_normal_day0.json \
  --html runs/viz/dqn_normal_day0.html --video runs/viz/dqn_normal_morning.mp4 --start 07:00 --end 10:00
python scripts/animate.py --data "$DATA" $CFG_ARGS --log runs/eval/eventlog_PPO_normal_day0.json \
  --html runs/viz/ppo_normal_day0.html
