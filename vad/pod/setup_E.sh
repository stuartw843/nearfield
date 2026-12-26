#!/bin/bash
# Model E data on a fresh RunPod pod (runpod/pytorch image). Every corpus is public; test splits are not fetched
# except where sim.py's own held-out test split needs them (LibriSpeech test-clean, ESC-50 fold 5).
set -x
D=/workspace/data; R=/workspace/rawE; mkdir -p $D $R /workspace/models; cd $D
apt-get update -qq && apt-get install -y -qq aria2 ffmpeg unzip >/dev/null 2>&1; echo APT_OK
pip install -q soxr soundfile pyroomacoustics scipy pyarrow 'transformers==4.46.3' num2words onnx onnxruntime 2>&1 | tail -1
pip install -q --no-deps --target /workspace/ortgpu onnxruntime-gpu==1.20.2 2>&1 | tail -1; echo PIP_OK
HF=https://huggingface.co/datasets
fetch() { aria2c -q -x 8 -s 8 -c -d "$(dirname $2)" -o "$(basename $2)" "$1" || echo "FAIL $1"; }

# LibriSpeech train-other-500 + dev/test-clean (HF parquet mirror), unpacked to flac
(for split in train.other.500 validation.clean test.clean; do
  mkdir -p ls_pq/$split
  for f in $(curl -s "https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/main/all/$split" | python3 -c "import json,sys; print(' '.join(x['path'] for x in json.load(sys.stdin)))"); do
    fetch $HF/openslr/librispeech_asr/resolve/main/$f ls_pq/$split/$(basename $f) &
  done
done
wait; echo LS_DL_OK
python3 /workspace/nearfield/vad/train/parquet2flac.py ls_pq/train.other.500 ls500/LibriSpeech/train-other-500 > /dev/null &
python3 /workspace/nearfield/vad/train/parquet2flac.py ls_pq/validation.clean LibriSpeech/dev-clean > /dev/null &
python3 /workspace/nearfield/vad/train/parquet2flac.py ls_pq/test.clean LibriSpeech/test-clean > /dev/null &
wait; rm -rf ls_pq; echo LS_OK) &

# Speech Commands, MUSAN, RIRS, ESC-50
fetch http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz $D/sc.tgz &
fetch https://openslr.elda.org/resources/17/musan.tar.gz $D/musan.tgz &
fetch https://openslr.elda.org/resources/28/rirs_noises.zip $D/rirs.zip &
fetch https://github.com/karoldvl/ESC-50/archive/master.zip $D/esc50.zip &

# Real speech for model E: FLEURS en_us train + validation, MSWC en train (spread over the alphabet) + dev
fetch $HF/google/fleurs/resolve/main/parquet-data/en_us/train-00000-of-00001.parquet $R/fleurs_en_us_train.parquet &
fetch $HF/google/fleurs/resolve/main/parquet-data/en_us/validation-00000-of-00001.parquet $R/fleurs_en_us_validation.parquet &
for i in 0 9 18 27 36 45 54 63 72 81; do
  fetch $HF/MLCommons/ml_spoken_words/resolve/main/data/opus/en/train/audio/$i.tar.gz $R/mswc_en_train$i.tar.gz &
done
for i in 0 6; do fetch $HF/MLCommons/ml_spoken_words/resolve/main/data/opus/en/dev/audio/$i.tar.gz $R/mswc_en_dev$i.tar.gz & done
# forced aligner
python3 -c "from huggingface_hub import snapshot_download as s; s('MahmoudAshraf/mms-300m-1130-forced-aligner', local_dir='/workspace/models/aligner')" &
# FSD50K dev non-speech (training negatives + a 10% holdout for the real dev set)
(cd /workspace/nearfield/vad/train && python3 fsd_dev.py $D --noise 120 --vocal 300 > /workspace/logs/fsd.log 2>&1) &
wait; echo DL_OK

mkdir -p sc && tar xzf sc.tgz -C sc && rm sc.tgz
tar xzf musan.tgz && rm musan.tgz
unzip -q rirs.zip && rm rirs.zip
unzip -q esc50.zip && rm esc50.zip
ln -sfn $D/fsd_dev_holdout $R/fsd_dev_holdout
du -sh $D/* $R/* | sort -h | tail -20
echo SETUP_DONE
