#!/bin/bash
# Model E on the pod: align the real speech pools, simulate V3 clips (Nearfield features on the GPU), train.
set -x
cd /workspace/nearfield/vad/train
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 real_train_prep.py --raw /workspace/rawE --aligner /workspace/models/aligner --out /workspace/poolsE --device cuda \
    --words 20000 --workers 14 || exit 1
ln -sfn /workspace/poolsE /workspace/data/pools
export VAD_SIM_V3=1 VAD_DATA=/workspace/data PYTHONPATH=/workspace/ortgpu
export LD_LIBRARY_PATH=$(ls -d /usr/local/lib/python3.11/dist-packages/nvidia/*/lib | tr '\n' ':')
python3 sim.py --split dev --n 1000 --shard 500 --seed0 5100000 --out /workspace/featsE --workers 18 --gpu 2 || exit 1
python3 sim.py --split train --n ${NTRAIN:-36000} --shard 1000 --seed0 3000000 --out /workspace/featsE --workers 18 --gpu 2 || exit 1
python3 train.py --feats /workspace/featsE --out /workspace/runE --epochs 25 --short-w 2 --silero || exit 1
echo E_DONE
