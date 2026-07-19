#!/bin/bash
# Stage 3 subprocess launcher wrapper.
# Sources conda + genesis env so the python child inherits a fully-configured env.
set -e
source /home/vipuser/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/robot/conda/envs/autosim
source /mnt/robot/genesis_vla_env.sh
export TMPDIR=/mnt/robot/tmp
cd /mnt/genesis-world-tour/stage3
exec python "$@"
