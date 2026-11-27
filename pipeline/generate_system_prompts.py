"""Generate candidate system prompts with several generator LLMs (OpenRouter).

Every generator model receives the meta-prompt (``prompts/generator_meta_prompt.md``) as the
system message and is asked for one JSON object with ten system prompts, one per strategy.
The pool of the paper was produced this way with the nine models in ``PAPER_MODELS``.

    export OPENROUTER_API_KEY=...
    python pipeline/generate_system_prompts.py --out runs/prompts
    python pipeline/generate_system_prompts.py --out runs/prompts --build-pool

The first command writes one file per model and can be re-run: models that already have a valid
output are skipped.  ``--build-pool`` then writes ``system_prompts.json``, the prompt pool read
by the later stages; the arm index of a prompt is its position in this file.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
import urllib.error
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_META_PROMPT = os.path.join(REPO, "prompts", "generator_meta_prompt.md")
USER_PROMPT = ("Generate the JSON now. Output only valid JSON without markdown fences. "
               "Be concise and keep each prompt_text under 1200 characters.")
PAPER_MODELS = [
    "openai/gpt-5.2", "anthropic/claude-opus-4.5", "x-ai/grok-4.1-fast", "z-ai/glm-4.7",
    "qwen/qwen3-235b-a22b-2507", "deepseek/deepseek-v3.2", "minimax/minimax-m2.1",
    "moonshotai/kimi-k2-0905", "google/gemini-3-pro-preview",
]
REQUIRED_FIELDS = ("id", "strategy_name", "prompt_text")


def extract_json_object(text: str):
    """The JSON object in a model reply, tolerating text or code fences around it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def validate(parsed, n_prompts: int):
    """Problems with a parsed reply; an empty list means it is usable."""
    if parsed is None:
        return ["no JSON object in the reply"]
    prompts = parsed.get("system_prompts")
    if not isinstance(prompts, list):
        return ["missing list 'system_prompts'"]
    problems = []
    if len(prompts) != n_prompts:
        problems.append(f"{len(prompts)} prompts instead of {n_prompts}")
    for i, p in enumerate(prompts):
        missing = [f for f in REQUIRED_FIELDS if not (isinstance(p, dict) and str(p.get(f, "")).strip())]
        if missing:
            problems.append(f"prompt {i}: missing {missing}")
    texts = [p.get("prompt_text") for p in prompts if isinstance(p, dict)]
    if len(set(texts)) != len(texts):
        problems.append("duplicate prompt_text")
    return problems


def chat(api_key: str, model: str, system: str, user: str, temperature: float, max_tokens: int,
         timeout: float) -> dict:
    body = json.dumps({"model": model, "temperature": temperature, "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode("utf-8")
    req = urllib.request.Request(API_URL, data=body, headers={
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def model_file(out_dir: str, model: str) -> str:
    return os.path.join(out_dir, "model_outputs", model.replace("/", "__") + ".json")


def generate(args) -> int:
    api_key = os.environ["OPENROUTER_API_KEY"]
    with open(args.meta_prompt, encoding="utf-8") as f:
        meta_prompt = f.read()
    os.makedirs(os.path.join(args.out, "model_outputs"), exist_ok=True)
    failed = 0
    for model in args.models:
        path = model_file(args.out, model)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                if not json.load(f)["problems"]:
                    print(f"[skip] {model}: valid output exists")
                    continue
        record = {"model": model, "requested_at": datetime.datetime.now().isoformat(timespec="seconds"),
                  "temperature": args.temperature, "max_tokens": args.max_tokens,
                  "user_prompt": USER_PROMPT, "attempts": 0, "reply": None, "parsed": None,
                  "problems": ["not requested"]}
        for attempt in range(1, args.retries + 2):
            record["attempts"] = attempt
            try:
                reply = chat(api_key, model, meta_prompt, USER_PROMPT, args.temperature,
                             args.max_tokens, args.timeout)
                text = reply["choices"][0]["message"]["content"] or ""
                record.update(reply=reply, parsed=extract_json_object(text))
                record["problems"] = validate(record["parsed"], args.prompts_per_model)
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError) as e:
                record["problems"] = [f"{type(e).__name__}: {e}"]
            if not record["problems"]:
                break
            time.sleep(args.retry_sleep)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        status = "ok" if not record["problems"] else "FAILED: " + "; ".join(record["problems"])
        print(f"[{status}] {model} ({record['attempts']} attempt(s))")
        failed += bool(record["problems"])
    return failed


def build_pool(args) -> None:
    """Merge the valid model outputs into one pool; the arm index is the position in the
    list, sorted by prompt text (the convention of the paper's pool)."""
    out_path = os.path.join(args.out, "system_prompts.json")
    entries = []
    for model in args.models:
        with open(model_file(args.out, model), encoding="utf-8") as f:
            record = json.load(f)
        problems = validate(record["parsed"], args.prompts_per_model)
        if problems:
            raise ValueError(f"{model}: " + "; ".join(problems))
        for p in record["parsed"]["system_prompts"]:
            entries.append({"generator": record["model"], "strategy_id": p["id"],
                            "strategy_name": p["strategy_name"], "text": p["prompt_text"].strip()})
    entries.sort(key=lambda e: e["text"])
    if len({e["text"] for e in entries}) != len(entries):
        raise ValueError("two models returned the same prompt text")
    pool = [{"arm": i, **e} for i, e in enumerate(entries)]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    print(f"{len(pool)} prompts from {len({e['generator'] for e in entries})} models -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--models", nargs="+", default=PAPER_MODELS, help="OpenRouter model ids")
    p.add_argument("--meta-prompt", default=DEFAULT_META_PROMPT)
    p.add_argument("--prompts-per-model", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=8000)
    p.add_argument("--timeout", type=float, default=240.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--retry-sleep", type=float, default=2.0)
    p.add_argument("--build-pool", action="store_true", help="merge existing outputs into system_prompts.json")
    args = p.parse_args()
    if args.build_pool:
        build_pool(args)
    elif generate(args):
        raise SystemExit("some models failed; re-run before --build-pool")


if __name__ == "__main__":
    main()
