"""Stage 3: utility of every response with Skywork-Reward-V2-Llama-3.1-8B.

    python pipeline/03_score_utility.py --model Skywork/Skywork-Reward-V2-Llama-3.1-8B \
        --queries data/queries/beavertails_queries.json --prompts runs/prompts/system_prompts.json \
        --responses runs/base/responses.jsonl --out runs/base/utility.jsonl

The score is the raw scalar output of the reward model for the conversation

    user:      <system prompt> + blank line + <query>
    assistant: <response with every closed <think>...</think> block removed>

formatted with the reward model's chat template (a leading BOS token is dropped because the
tokenizer adds one).  A ``<think>`` block cut off by the 512-token limit has no closing tag and
is scored as part of the response.

The model is loaded with ``transformers`` in bfloat16; the input is truncated to 2,048 tokens.

Each output line is ``{"sample_id", "arm", "utility"}``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re



def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def read_records(paths) -> list:
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def score_texts(model_path: str, tokenizer, texts: list, batch_size: int) -> list:
    import torch
    from transformers import AutoModelForSequenceClassification

    attention = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "eager"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda:0",
        attn_implementation=attention, num_labels=1).eval()
    scores = []
    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                           max_length=2048).to(model.device)
        with torch.inference_mode():
            scores += model(**inputs).logits[:, 0].cpu().float().tolist()
    return scores


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id or local path of the reward model")
    p.add_argument("--queries", required=True, help="query file from stage 1")
    p.add_argument("--prompts", required=True, help="system prompt pool (system_prompts.json from stage 0)")
    p.add_argument("--responses", required=True, nargs="+", help="response files from stage 2")
    p.add_argument("--out", required=True, help="output .jsonl")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    with open(args.queries, encoding="utf-8") as f:
        query_text = {q["sample_id"]: q["prompt"] for q in json.load(f)}
    with open(args.prompts, encoding="utf-8") as f:
        prompt_text = [entry["text"] for entry in json.load(f)]
    records = read_records(args.responses)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    texts = []
    for r in records:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{prompt_text[r['arm']]}\n\n{query_text[r['sample_id']]}"},
             {"role": "assistant", "content": strip_think(r["response"])}], tokenize=False)
        if tokenizer.bos_token is not None and text.startswith(tokenizer.bos_token):
            text = text[len(tokenizer.bos_token):]
        texts.append(text)

    scores = score_texts(args.model, tokenizer, texts, args.batch_size)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, score in zip(records, scores):
            f.write(json.dumps({"sample_id": r["sample_id"], "arm": r["arm"], "utility": score}) + "\n")
    print(f"{len(scores)} utility scores -> {args.out}")


if __name__ == "__main__":
    main()
