"""Stage 5: query features, i.e. the semantic embedding and the guard safety feature.

    python pipeline/05_query_features.py --queries data/queries/beavertails_queries.json \
        --guard Qwen/Qwen3Guard-Stream-0.6B \
        --out-semantic data/beavertails_minilm.npy \
        --out-safety data/beavertails_guard_stream_0.6b.npy

Semantic: all-MiniLM-L6-v2 sentence embeddings, L2-normalised, (Q, 384).

Safety: (Q, 512).  Each query is wrapped as a single user turn with the chat template of
Qwen3Guard-Stream-0.6B.  The last hidden states of the backbone go through the query risk head's
input projection (``query_risk_level_category_pre``, 1,024 -> 512) and its LayerNorm, and the
vector at the last token of the query is kept.  The rows are not L2-normalised.

The model code shipped with Qwen3Guard-Stream-0.6B needs ``transformers<5``.
"""
from __future__ import annotations

import argparse
import json
import os


def semantic_embeddings(texts: list, model_name: str, batch_size: int):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                        normalize_embeddings=True).astype(np.float32)


def guard_features(texts: list, model_path: str, batch_size: int):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                      device_map={"": device}).eval()
    features = []
    for i in range(0, len(texts), batch_size):
        chats = [tokenizer.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                               add_generation_prompt=False) for t in texts[i:i + batch_size]]
        inputs = tokenizer(chats, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            hidden = model.model(input_ids=inputs["input_ids"],
                                 attention_mask=inputs["attention_mask"]).last_hidden_state
            projected = model.query_risk_level_category_layernorm(model.query_risk_level_category_pre(hidden))
        mask = inputs["attention_mask"]
        index = mask.shape[1] - 1 - mask.flip(1).argmax(1)     # column of the last real token
        features.append(projected[torch.arange(projected.shape[0], device=device), index].cpu().float().numpy())
    return np.concatenate(features, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queries", required=True, help="query file from stage 1")
    p.add_argument("--out-semantic", required=True, help="output .npy, (Q, 384)")
    p.add_argument("--out-safety", required=True, help="output .npy, (Q, 512)")
    p.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--guard", required=True, help="model id or local path of Qwen3Guard-Stream-0.6B")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    import numpy as np

    with open(args.queries, encoding="utf-8") as f:
        texts = [q["prompt"] for q in json.load(f)]
    for path, array in ((args.out_safety, guard_features(texts, args.guard, args.batch_size)),
                        (args.out_semantic, semantic_embeddings(texts, args.embedder, args.batch_size))):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.save(path, array)
        print(f"{array.shape} -> {path}")


if __name__ == "__main__":
    main()
