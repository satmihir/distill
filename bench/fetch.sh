#!/bin/sh
# Downloads the three benchmarks, and the prompts their own evaluations use, into bench/data.
# About 1.5 GB. Run it from the repository's root. Nothing here needs an account.
set -e
mkdir -p bench/data/beam bench/data/upstream
cd bench/data
hub=https://huggingface.co/datasets
raw=https://raw.githubusercontent.com

curl -fL -o longmemeval_s_cleaned.json $hub/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
curl -fL -o locomo10.json $raw/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json
for size in 100K 500K 1M; do
    curl -fL -o beam/$size.parquet $hub/Mohammadta/BEAM/resolve/main/data/$size-00000-of-00001.parquet
done
curl -fL -o beam/10M-0.parquet $hub/Mohammadta/BEAM-10M/resolve/main/data/10M-00000-of-00002.parquet
curl -fL -o beam/10M-1.parquet $hub/Mohammadta/BEAM-10M/resolve/main/data/10M-00001-of-00002.parquet

curl -fL -o upstream/beam.py $raw/mohammadtavakoli78/BEAM/b2da22eac88bb0874c64665f13457eb99835774a/src/prompts.py
curl -fL -o upstream/mem0-beam.py $raw/mem0ai/memory-benchmarks/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/benchmarks/beam/prompts.py
curl -fL -o upstream/mem0-locomo.py $raw/mem0ai/mem0/v1.0.0/evaluation/metrics/llm_judge.py

# The prompts, as texts with <context> and <question> where the scripts here put them.
python3 ../upstream.py upstream/beam.py answer_generation_for_rag > beam-official.txt
python3 ../upstream.py upstream/beam.py unified_llm_judge_base_prompt > beam-judge.txt
{ python3 ../upstream.py upstream/mem0-beam.py ANSWER_GENERATION_PROMPT; echo; } |
    sed -e 's/{question}/<question>/' -e 's/{memories}/<context>/' > beam-mem0.txt
python3 ../upstream.py upstream/mem0-locomo.py ACCURACY_PROMPT > locomo-judge.txt
