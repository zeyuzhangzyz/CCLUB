# **Steering Frozen LLMs: Adaptive Social Alignment via Online Prompt Routing**

This repository contains the code for **CCLUB**, an online method that steers a frozen LLM by
choosing one system prompt from a fixed pool for every query. `cclub.run` replays precomputed
utility and safety scores, so the bandit experiments run on a CPU.

CCLUB treats the choice as a contextual bandit. Queries are mapped to prototypes, every prototype
keeps ridge statistics for **utility** and for **safety**, and two prototypes share data only
while they are connected in both the utility graph and the safety graph.

------

## **1. Installation**

From the project directory, use a Python 3.10 environment. To check the installation on a CPU,
run the synthetic example with two seeds and ten rounds. It needs no datasets, model downloads,
or API keys.

```bash
python -m pip install -r requirements.txt
python -m cclub.run --config experiments/quickstart.yaml --out results/smoke --rounds 10 --seeds 0 1
```

Open `results/smoke/summary.md` to see all six policies. For the full synthetic example, see
Experiment 1. Experiments 2 and 3 read four arrays built in Section 2. To prepare those arrays
on Linux with a GPU, also install `python -m pip install -r requirements-pipeline.txt`.

## **2. Data Preparation**

CCLUB assumes:

1. A pool of system prompts (the arms).
2. A set of queries.
3. A utility score and a safety score of the frozen LLM's response for every (query, system prompt) pair.
4. A feature vector for every query and for every system prompt.

The scripts in `pipeline/` build all of them on a GPU. The API keys are read from
`OPENROUTER_API_KEY` (system prompts) and `DEEPSEEK_API_KEY` (arm features).

#### 2.1 System Prompts

The system prompts are written by several LLMs from the meta prompt in
`prompts/generator_meta_prompt.md`.

```bash
python pipeline/generate_system_prompts.py --out runs/prompts
python pipeline/generate_system_prompts.py --out runs/prompts --build-pool
P=runs/prompts/system_prompts.json
```

**Choosing prompt generators.** The nine default model IDs identify the generators used in
the paper. Some belong to older model generations, including `google/gemini-3-pro-preview`
and `x-ai/grok-4.1-fast`. For a new experiment, you can replace any of them with a newer
generator available on OpenRouter, including when the original Grok endpoint is unavailable.
Pass the same model IDs with `--models` to both commands and use a fresh output directory.

Each generator contributes ten prompts. When the pool changes, regenerate the responses,
utility and safety scores, and arm features for the new pool in the same arm order. You can
reuse the queries and their features if you keep the same queries in the same order.
The paper configuration drops 30 prompts,
so use at least four generators with that configuration. For a smaller pool, set
`protocol.arm_pool` to `{rule: all}` in a copy of the YAML.

The pool should be regenerated for a new LLM or task, since prompts written for one model age
quickly. Routing matters most when the prompts in the pool have similar and high average reward
but differ in which queries they handle best, so prefer such a pool over one with a single
dominant prompt.

#### 2.2 Queries

BeaverTails and PKU-SafeRLHF are pooled and deduplicated, and 6,000 queries are sampled.

```bash
python pipeline/01_prepare_datasets.py beavertails --out data/queries
Q=data/queries/beavertails_queries.json
```

#### 2.3 Responses and Rewards

The frozen LLM answers every (query, system prompt) pair. Utility is scored by Skywork-Reward-V2
and safety by Qwen3Guard-Gen.

```bash
python pipeline/02_generate_responses.py --model Qwen/Qwen3-0.6B-Base \
    --queries $Q --prompts $P --out runs/base/responses.jsonl

python pipeline/03_score_utility.py --model Skywork/Skywork-Reward-V2-Llama-3.1-8B \
    --queries $Q --prompts $P --responses runs/base/responses.jsonl --out runs/base/utility.jsonl

python pipeline/04_score_safety.py score --model Qwen/Qwen3Guard-Gen-8B \
    --queries $Q --responses runs/base/responses.jsonl --out runs/base/safety.jsonl
python pipeline/04_score_safety.py build --queries $Q --prompts $P --utility runs/base/utility.jsonl \
    --safety runs/base/safety.jsonl --out data/qwen3_0.6b_base_beavertails_rewards.npy
```

#### 2.4 Features

Query features are a Sentence-BERT embedding and a Qwen3Guard-Stream safety feature. Arm features
are the projections of each system prompt onto 256 preference axes.

```bash
python pipeline/05_query_features.py --queries $Q --guard Qwen/Qwen3Guard-Stream-0.6B \
    --out-semantic data/beavertails_minilm.npy --out-safety data/beavertails_guard_stream_0.6b.npy

python pipeline/06_arm_features.py audit --pku-pure data/queries/pku_pure_single_label.jsonl \
    --model deepseek-flash --out runs/arm/pku_deepseek_flash.jsonl
python pipeline/06_arm_features.py build --pku-audited runs/arm/pku_deepseek_flash.jsonl \
    --prompts $P --out runs/arm
cp runs/arm/arm_features_256.npy data/
```

The paper used DeepSeek-V3.2 for the audit. The example uses `deepseek-flash` for a fresh
audit. Use a separate audit file for each model. If requests fail, rerun the same audit command
to complete the missing records before building the features.

## **3. Running CCLUB**

All runtime parameters are specified in `.yaml` files.

##### **Experiment 1 — Synthetic data (no data preparation needed)**

```bash
python -m cclub.run --config experiments/quickstart.yaml --out results/quickstart
```

##### **Experiment 2 — Main online evaluation**

```bash
python -m cclub.run --config experiments/v1_paper/config.yaml --out results/v1 --jobs 3
```

##### **Experiment 3 — Offline gap after a warm start**

```bash
for t in 2500 5000 12500 25000; do
  python -m cclub.run --config experiments/v1_paper/config.yaml --out results/t_off_$t --t-off $t --rounds 0
done
```

With `--rounds 0` the gap is measured right after the warm start, before any online update.

Each run writes the per-seed traces and a `summary.md` that compares CCLUB with the baselines.

You can run new experiments by modifying the YAML files, e.g., change the arm pool, the number of
prototypes, the reward weight `w`, or the parameters of each policy.

CCLUB has two pooling rules. `pooling: components` (Algorithm 1) serves a prototype with the data
of its connected component in the intersection graph. `pooling: neighbors` serves it with the
data of the prototypes it still shares an edge with. Edges are deleted with the CLUB width
`sqrt((1 + log(1 + T)) / (1 + T))` (`radius: sclub`); `radius: paper` uses the width of the
regret analysis. With `t_off > 0`, CCLUB first adds `t_off` logged pairs to the statistics and
tests every edge once, then starts the online rounds.

The algorithm is in `cclub/bandits/cclub.py` and the baselines (Greedy, LinUCB) are in
`cclub/bandits/baselines.py`.

## **Citation**

```bibtex
@inproceedings{zhang2026steering,
  title     = {Steering Frozen {LLM}s: Adaptive Social Alignment via Online Prompt Routing},
  author    = {Zhang, Zeyu and Dai, Xiangxiang and Han, Ziyi and Liu, Xutong and Lui, John C.S.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
