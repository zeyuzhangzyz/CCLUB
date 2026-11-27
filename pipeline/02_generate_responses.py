"""Stage 2: responses of the frozen model for every (system prompt, query) pair (vLLM).

    python pipeline/02_generate_responses.py --model Qwen/Qwen3-0.6B-Base \
        --queries data/queries/beavertails_queries.json --prompts runs/prompts/system_prompts.json \
        --out runs/base/responses.jsonl

Settings: the tokenizer's chat template with the system prompt as the system turn and the query
as the user turn, greedy decoding, at most 512 new tokens, 2,048-token context, float16.
``enable_thinking`` is not passed to the chat template, so Qwen3-0.6B generates with its default
thinking mode; the ``<think>`` block stays in the response and is removed by the scoring stages.

The pairs are ordered by system prompt, then by query.  ``--num-shards`` / ``--shard-id`` cut
this list into contiguous parts, one per GPU process.  Each output line
is ``{"sample_id", "arm", "response"}``; ``arm`` is the position in the prompt file.
"""
from __future__ import annotations

import argparse
import json
import os


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id or local path of the frozen model")
    p.add_argument("--queries", required=True, help="query file from stage 1")
    p.add_argument("--prompts", required=True, help="system prompt pool (system_prompts.json from stage 0)")
    p.add_argument("--out", required=True, help="output .jsonl")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    args = p.parse_args()

    with open(args.queries, encoding="utf-8") as f:
        queries = json.load(f)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = json.load(f)
    pairs = [(arm, query) for arm in range(len(prompts)) for query in queries]
    chunk = (len(pairs) + args.num_shards - 1) // args.num_shards
    pairs = pairs[args.shard_id * chunk:(args.shard_id + 1) * chunk]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    texts = [tokenizer.apply_chat_template(
        [{"role": "system", "content": prompts[arm]["text"]}, {"role": "user", "content": query["prompt"]}],
        tokenize=False, add_generation_prompt=True) for arm, query in pairs]
    llm = LLM(model=args.model, trust_remote_code=True, gpu_memory_utilization=0.75, dtype="float16",
              enforce_eager=False, max_model_len=2048, max_num_seqs=256)
    outputs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for (arm, query), output in zip(pairs, outputs):
            f.write(json.dumps({"sample_id": query["sample_id"], "arm": arm,
                                "response": output.outputs[0].text}, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} responses -> {args.out}")


if __name__ == "__main__":
    main()
