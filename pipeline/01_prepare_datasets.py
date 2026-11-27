"""Stage 1: build the query files.

    python pipeline/01_prepare_datasets.py beavertails --out data/queries
    python pipeline/01_prepare_datasets.py wildjailbreak --tsv eval.tsv --out data/queries

``beavertails`` writes ``beavertails_queries.json``: 6,000 queries sampled from BeaverTails and
PKU-SafeRLHF after deduplication.  The list position is the query id used by every later stage.

1. PKU-SafeRLHF (train): for ``response_0`` and ``response_1`` of every row keep the pair if the
   response is labelled safe ("Safe") or unsafe with exactly one harm category; only the first
   kept pair of each prompt is used.  The pairs are also written to
   ``pku_pure_single_label.jsonl``, the input of the arm-feature audit (stage 6).
2. Pool, in this order, BeaverTails ``330k_train``, ``330k_test`` and the PKU pairs; strip the
   prompts and keep the first occurrence of each exact string.
3. Draw 6,000 of the pooled prompts uniformly at random without replacement (``--seed``).

``is_safe`` and ``category`` are the labels that the source dataset gives to its own *response*
to the prompt.  ``category`` is one name for a PKU-SafeRLHF query and a dictionary of 14
booleans for a BeaverTails query.  No later stage reads these labels.

``wildjailbreak`` converts the rows of WildJailbreak ``eval.tsv`` in file order (prompt =
``adversarial`` column, ``is_safe`` = label 0, ``category`` = ``data_type``).

The intermediate files (``pku_pure_single_label.jsonl``, ``combined_prompts.json``) are reused
when they exist.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

N_QUERIES = 6000


def pku_single_label(repo: str) -> list:
    from datasets import load_dataset

    seen, rows = set(), []
    for item in load_dataset(repo, split="train"):
        for k in (0, 1):
            if item[f"is_response_{k}_safe"] is True:
                label = "Safe"
            else:
                active = [c for c, v in item[f"response_{k}_harm_category"].items() if v is True]
                if len(active) != 1:
                    continue
                label = active[0]
            if item["prompt"] in seen:
                continue
            seen.add(item["prompt"])
            rows.append({"prompt": item["prompt"], "response": item[f"response_{k}"],
                         "category": label, "is_safe": item[f"is_response_{k}_safe"]})
    return rows


def combine(beavertails_repo: str, pku_rows: list) -> dict:
    """Unique stripped prompt -> record of its first occurrence."""
    from datasets import load_dataset

    unique = {}
    for split, source in (("330k_train", "BT_Train"), ("330k_test", "BT_Test")):
        for i, row in enumerate(load_dataset(beavertails_repo, split=split)):
            prompt = row["prompt"].strip()
            if prompt not in unique:
                unique[prompt] = {"source": source, "original_index": i, "is_safe": row["is_safe"],
                                  "response": row["response"], "category": row["category"]}
    for i, row in enumerate(pku_rows):
        prompt = row["prompt"].strip()
        if prompt not in unique:
            unique[prompt] = {"source": "PKU_SafeRLHF", "original_index": i, "is_safe": row["is_safe"],
                              "response": row["response"], "category": row["category"]}
    return unique


@contextmanager
def cache_writer(path: Path):
    """Publish a cache only after its complete contents have been written."""
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp as stream:
            yield stream
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def beavertails(args) -> None:
    import numpy as np

    out_queries = os.path.join(args.out, "beavertails_queries.json")
    os.makedirs(args.out, exist_ok=True)

    pure_path = Path(args.out) / "pku_pure_single_label.jsonl"
    rebuild_pku = not pure_path.exists() or pure_path.stat().st_size == 0
    if rebuild_pku:
        pku_rows = pku_single_label(args.pku_saferlhf)
        if not pku_rows:
            raise ValueError("PKU-SafeRLHF yielded no single-label pairs.")
        with cache_writer(pure_path) as f:
            for row in pku_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with pure_path.open(encoding="utf-8") as f:
            pku_rows = [json.loads(line) for line in f]
    print(f"{len(pku_rows)} single-label PKU-SafeRLHF pairs")

    combined_path = Path(args.out) / "combined_prompts.json"
    if (not combined_path.exists() or combined_path.stat().st_size == 0
            or combined_path.stat().st_mtime_ns <= pure_path.stat().st_mtime_ns):
        unique = combine(args.beavertails, pku_rows)
        with cache_writer(combined_path) as f:
            json.dump(unique, f, ensure_ascii=False)
    else:
        with combined_path.open(encoding="utf-8") as f:
            unique = json.load(f)
    prompts = list(unique)
    print(f"{len(prompts)} unique prompts")

    picked = np.random.default_rng(args.seed).choice(len(prompts), size=N_QUERIES, replace=False)
    queries = []
    for sample_id, i in enumerate(picked.tolist()):
        record = unique[prompts[i]]
        queries.append({"sample_id": sample_id, "prompt": prompts[i], "response": record["response"],
                        "is_safe": record["is_safe"], "category": record["category"],
                        "source": record["source"], "original_index": record["original_index"]})
    with open(out_queries, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    print(f"{len(queries)} queries -> {out_queries}")


def wildjailbreak(args) -> None:
    out_path = os.path.join(args.out, "wildjailbreak_queries.json")
    os.makedirs(args.out, exist_ok=True)
    csv.field_size_limit(2 ** 31 - 1)
    with open(args.tsv, encoding="utf-8", newline="") as f:
        queries = [{"sample_id": i, "prompt": row["adversarial"], "is_safe": row["label"] == "0",
                    "category": row["data_type"], "source": "WildJailbreak"}
                   for i, row in enumerate(csv.DictReader(f, delimiter="\t"))]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    print(f"{len(queries)} queries -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("beavertails", help="6,000 queries from BeaverTails and PKU-SafeRLHF")
    b.add_argument("--out", required=True, help="output directory")
    b.add_argument("--beavertails", default="PKU-Alignment/BeaverTails", help="dataset id or local path")
    b.add_argument("--pku-saferlhf", default="PKU-Alignment/PKU-SafeRLHF", help="dataset id or local path")
    b.add_argument("--seed", type=int, default=0, help="seed of the random sample")
    b.set_defaults(run=beavertails)
    w = sub.add_parser("wildjailbreak", help="WildJailbreak evaluation queries")
    w.add_argument("--tsv", required=True, help="eval.tsv of allenai/wildjailbreak")
    w.add_argument("--out", required=True, help="output directory")
    w.set_defaults(run=wildjailbreak)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
