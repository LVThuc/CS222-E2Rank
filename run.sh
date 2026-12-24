#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="$PWD/cache/huggingface" PYTHONPATH="$PWD/llm4ranking/src" OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1
vi=(VieQuADRetrieval VixSTORY ViHERMES)
checkout() {
  if [[ ! -d "$1" ]]; then
    git clone --no-checkout "https://github.com/$2.git" "$1"
    git -C "$1" checkout --detach "$3"
  fi
  [[ $(git -C "$1" rev-parse HEAD) == "$3" ]] || { echo "Check revision of $1"; exit 1; }
}
mkdir -p results/bm25
case ${1:-} in
  setup)
    checkout E2Rank Alibaba-NLP/E2Rank 1061c58da89ca2e484372cb3a9fe7e29a7394d0e
    checkout llm4ranking liuqi6777/llm4ranking 342428549f0611372b83b7bce6a0d547eb4af1c5
    python fetch.py
    for d in "${vi[@]}"; do python evaluate_vi.py "$d"; done ;;
  bm25)
    root=$PWD
    for d in dl19 scifact "${vi[@]}"; do
      out="$root/results/bm25/$d.jsonl"
      if [[ ! -s "$out" ]]; then
        case "$d" in
          dl19|scifact)
            (cd E2Rank && python src/eval.py --model "$root/model" --rank-method listwise \
              --datasets "$d" --retriever bm25 --topk 100 --num-input-docs 20 --save-to "$out") 2>&1 | tee "$out.log" ;;
          *) python evaluate_vi_fast.py "$d" --output "$out" ;;
        esac
      fi
      python verify_full_result.py "$d" "$out" > "results/bm25/$d.verified.json"
    done ;;
  dense)
    for d in scifact "${vi[@]}"; do
      out="results/dense/$d"
      [[ -s "$out/summary.json" ]] || python evaluate_dense_four.py "$d" --output "$out"
    done ;;
  rank) python -u rank.py ;;
  agent)
    cd agent
    python fetch.py
    python prepare.py
    for name in e5 e2; do python gpu_build.py "$name"; done
    python -u pilot.py ;;
  mmr)
    for method in top20 mmr; do
      python evaluate_dense_four.py VixSTORY --pilot "$method" --output "results/pilot/$method"
    done ;;
  *) echo 'Usage: bash run.sh setup|bm25|dense|rank|agent|mmr'; exit 2 ;;
esac
