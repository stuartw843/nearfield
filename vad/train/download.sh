#!/bin/bash
# Fetch training/eval corpora onto the pod. Everything public, no auth.
set -x
D=/workspace/data; mkdir -p $D && cd $D
get() { [ -f "$2.done" ] || { wget -q -c "$1" -O "$2" && touch "$2.done"; }; }
get https://www.openslr.org/resources/12/train-clean-100.tar.gz ls100.tgz &
get https://www.openslr.org/resources/12/train-other-500.tar.gz ls500.tgz &
get https://www.openslr.org/resources/12/test-clean.tar.gz lstc.tgz &
get https://www.openslr.org/resources/12/dev-clean.tar.gz lsdc.tgz &
get http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz sc.tgz &
get https://www.openslr.org/resources/17/musan.tar.gz musan.tgz &
get https://www.openslr.org/resources/28/rirs_noises.zip rirs.zip &
get https://github.com/karoldvl/ESC-50/archive/master.zip esc50.zip &
get https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip ami_ann.zip &
wait
for f in ls100 lstc lsdc; do [ -d LibriSpeech/$f.x ] || { tar xzf $f.tgz && touch LibriSpeech/$f.x; } & done
mkdir -p sc && (cd sc && [ -f x ] || { tar xzf ../sc.tgz && touch x; }) &
[ -d musan ] || tar xzf musan.tgz --exclude='musan/speech' &
[ -d RIRS_NOISES ] || unzip -q rirs.zip &
[ -d ESC-50-master ] || unzip -q esc50.zip &
mkdir -p ami_ann && (cd ami_ann && unzip -oq ../ami_ann.zip) &
wait
# a 120h slice of train-other-500 for speaker/condition diversity (other = harder, more varied speakers)
mkdir -p ls500 && tar xzf ls500.tgz -C ls500 --wildcards 'LibriSpeech/train-other-500/[1-3]*' 2>/dev/null
# AMI test/dev meetings: individual headsets + single distant mic (real near-vs-crosstalk eval)
mkdir -p ami && cd ami
for m in ES2004a ES2004b ES2004c ES2004d IS1009a IS1009b IS1009c IS1009d TS3003a TS3003b TS3003c TS3003d EN2002a EN2002b; do
  for c in Headset-0 Headset-1 Headset-2 Headset-3 Array1-01; do
    sub=audio; [ $c = Array1-01 ] && sub=audio
    [ -s $m.$c.wav ] || wget -q https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$m.$c.wav -O $m.$c.wav &
  done
done
wait
du -sh $D/*
echo DOWNLOAD_DONE
