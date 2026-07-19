#!/bin/bash
# Env-count gradient OOM test: 256/512/1024/2048 envs x 2 iters each.
# Records peak VRAM per config. If 2048 OOMs, the full run will use the largest that works.
set -e
source /home/vipuser/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/robot/conda/envs/autosim
source /mnt/robot/genesis_vla_env.sh
export TMPDIR=/mnt/robot/tmp
cd /mnt/genesis-world-tour/stage3

RESULT=/mnt/robot/tmp/gradient_results.txt
echo "=== env-count gradient test $(date) ===" > "$RESULT"

for N in 256 512 1024 2048; do
  echo "" >> "$RESULT"
  echo "----- num_envs=$N -----" >> "$RESULT"
  # clean prior logs for this exp
  rm -rf "logs/grad-$N"
  # run; capture output, tolerate failure (OOM) without aborting the loop
  set +e
  python train_subprocess.py --num_envs "$N" --max_iterations 2 --exp_name "grad-$N" > "/mnt/robot/tmp/grad-$N.log" 2>&1
  RC=$?
  set -e
  echo "exit_code=$RC" >> "$RESULT"
  if [ $RC -eq 0 ]; then
    echo "RESULT: num_envs=$N OK" >> "$RESULT"
    # grep mean reward + steps/sec from the last iteration
    grep -E "Steps per second|Mean reward" "/mnt/robot/tmp/grad-$N.log" | tail -2 >> "$RESULT"
  else
    echo "RESULT: num_envs=$N FAILED" >> "$RESULT"
    tail -5 "/mnt/robot/tmp/grad-$N.log" >> "$RESULT"
  fi
  # peak VRAM during run is hard to capture post-hoc; snapshot after
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader >> "$RESULT"
  # clean up to free disk between runs (keep .pt out of /mnt)
  rm -rf "logs/grad-$N"
  sleep 3
done

echo "" >> "$RESULT"
echo "=== gradient test done $(date) ===" >> "$RESULT"
echo "GRADIENT_TEST_COMPLETE" >> "$RESULT"
