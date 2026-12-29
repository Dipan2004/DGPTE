#!/usr/bin/env bash
# Reproduce every tokenizer measurement in results/. Needs corpus/ (python3 build_proxy_corpus.py ...)
# and `cargo build --release`. Each run writes one JSON object. Stage name as $1 runs one stage only.
set -euo pipefail
cd "$(dirname "$0")"
B=./target/release/tokenizer_bench
TR=corpus/train.jsonl; HO=corpus/heldout.jsonl
mkdir -p results artifacts
run() { local name=$1; shift; echo ">> $name" >&2; "$@" > "results/$name.json"; cat "results/$name.json" >&2; }
stage=${1:-all}

if [[ $stage == all || $stage == train ]]; then
  for v in 8192 16384 32768; do run hf_train_v$v $B hf-train $TR $v artifacts/hf_v$v.json; done
  run hf_train_v16384_repeat $B hf-train $TR 16384 artifacts/hf_v16384_repeat.json
  RAYON_NUM_THREADS=1 run hf_train_v16384_t1 $B hf-train $TR 16384 artifacts/hf_v16384_t1.json
  run custom_train_v16384 $B custom-train $TR 16384 artifacts/custom_v16384.txt
  run custom_train_v16384_repeat $B custom-train $TR 16384 artifacts/custom_v16384_repeat.txt
  RAYON_NUM_THREADS=1 run custom_train_v16384_t1 $B custom-train $TR 16384 artifacts/custom_v16384_t1.txt
fi
if [[ $stage == all || $stage == encode ]]; then
  for v in 8192 16384 32768; do run hf_encode_v$v $B hf-encode artifacts/hf_v$v.json $HO; done
  RAYON_NUM_THREADS=1 run hf_encode_v16384_t1 $B hf-encode artifacts/hf_v16384.json $HO
  run hf022_encode_v16384 $B hf022-encode artifacts/hf_v16384.json $HO
  run custom_encode_v16384 $B custom-encode artifacts/custom_v16384.txt $HO
  RAYON_NUM_THREADS=1 run custom_encode_v16384_t1 $B custom-encode artifacts/custom_v16384.txt $HO
  run special_check $B special-check artifacts/hf_v16384.json
  python3 -I python_overhead.py artifacts/hf_v16384.json $HO > results/python_overhead.json
fi
# Throughput only: held-out is ~2 MB (milliseconds), so speed is also timed on the 45.7 MB train split.
# Compression (bytes/token) is read from the held-out runs above, never from these.
if [[ $stage == all || $stage == throughput ]]; then
  for t in 1 2; do
    RAYON_NUM_THREADS=$t run tput_hf_t$t $B hf-encode artifacts/hf_v16384.json $TR
    RAYON_NUM_THREADS=$t run tput_hf022_t$t $B hf022-encode artifacts/hf_v16384.json $TR
    RAYON_NUM_THREADS=$t run tput_custom_t$t $B custom-encode artifacts/custom_v16384.txt $TR
  done
  python3 -I python_overhead.py artifacts/hf_v16384.json $TR > results/tput_python.json
fi
if [[ $stage == all || $stage == vocab ]]; then
  python3 -I vocab_study.py $HO artifacts/hf_v8192.json artifacts/hf_v16384.json artifacts/hf_v32768.json > results/vocab_study.json
fi
