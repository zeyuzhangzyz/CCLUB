"""Config-driven experiments: paired seeds and summaries."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional

import numpy as np
import yaml

from .bandits.base import Policy, RandomPolicy
from .bandits.baselines import EpsGreedy, LinUCB
from .bandits.cclub import CCLUB
from .data import Bundle, load_bundle, synthetic_bundle
from .protocols import Task, build_task, draw_streams
from .simulate import run_trace


def make_policy(spec: dict, task: Task) -> Policy:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "random":
        return RandomPolicy(task.env.n_arms)
    if kind == "greedy":
        return EpsGreedy(task.env.n_arms, **spec)
    if kind == "linucb":
        return LinUCB(task.arm_features, **spec)
    if kind == "cclub":
        return CCLUB(task.arm_features, task.n_prototypes, **spec)
    raise ValueError(f"unknown policy type {kind!r}")


def _load(cfg: dict, config_dir: str) -> Bundle:
    data = cfg["data"]
    if data.get("synthetic"):
        return synthetic_bundle(**{k: v for k, v in data.items() if k != "synthetic"})
    return load_bundle(data, root=os.path.join(config_dir, data["root"]))   # root is relative to the config file


def run_seed(args) -> dict:
    cfg, policies, config_dir, seed = args
    bundle = _load(cfg, config_dir)
    w = float(cfg["protocol"]["w"])
    task = build_task(bundle, cfg["protocol"], seed)
    run = cfg["run"]
    rounds = int(run["rounds"])
    stream, w_stream, warm = draw_streams(task, rounds, w, seed, t_off=int(run.get("t_off", 0)))
    every = int(run.get("checkpoint_every", 0))
    checkpoints = [*range(0, rounds, every), rounds] if every > 0 else []
    out = {"seed": seed, "arm_pool": task.arm_pool.tolist(), "policies": {}}
    for name, spec in policies.items():
        policy = make_policy(spec, task)
        t0 = time.time()
        trace = run_trace(policy, task.env, stream, w_stream, warm_start=warm,
                          rng=np.random.default_rng([seed, 13]), checkpoints=checkpoints,
                          test_queries=task.test_queries, test_w=w)
        trace["seconds"] = time.time() - t0
        out["policies"][name] = trace
    return out


def _mean_se(v: np.ndarray):
    v = np.asarray(v, dtype=np.float64)
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return float(v.mean()), se


def paired_bootstrap(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0):
    """Mean of the paired differences and its percentile-bootstrap 95% interval."""
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(len(diff), size=(n_boot, len(diff)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def summarize(results: List[dict], reference: str = "CCLUB") -> dict:
    names = list(results[0]["policies"])

    def last(a):                      # 0 when there are no online rounds
        return float(a[-1]) if len(a) else 0.0

    metrics = {
        "cum_reward": lambda t: last(t["cum_reward"]),
        "cum_safety": lambda t: last(t["cum_safety"]),
        "cum_utility": lambda t: last(t["cum_utility"]),
        "cum_regret": lambda t: last(t["cum_regret"]),
        "mean_gap": lambda t: float(np.mean(t["gap"])) if len(t["gap"]) else float("nan"),
        "final_gap": lambda t: float(t["gap"][-1]) if len(t["gap"]) else float("nan"),
        "final_components": lambda t: float(t["final_components"]),
    }
    values = {n: {m: np.array([f(r["policies"][n]) for r in results]) for m, f in metrics.items()}
              for n in names}
    summary = {"n_seeds": len(results), "policies": {}, "paired_vs_reference": {}}
    for n in names:
        summary["policies"][n] = {m: dict(zip(("mean", "se"), _mean_se(v))) for m, v in values[n].items()}
    if reference in names and len(results) > 1:
        summary["reference"] = reference
        for n in names:
            if n == reference:
                continue
            summary["paired_vs_reference"][n] = {
                m: dict(zip(("mean_diff", "ci_low", "ci_high"),
                            paired_bootstrap(values[reference][m] - values[n][m])))
                for m in ("cum_reward", "mean_gap")}
    return summary


def to_markdown(summary: dict) -> str:
    lines = [f"Seeds: {summary['n_seeds']} (mean ± SE)", "",
             "| Policy | Cum. reward | Cum. safety | Cum. utility | Mean gap | Final gap | Components |",
             "|---|---|---|---|---|---|---|"]
    for n, m in summary["policies"].items():
        def f(k, digits=1):
            return f"{m[k]['mean']:.{digits}f} ± {m[k]['se']:.{digits}f}"
        lines.append(f"| {n} | {f('cum_reward')} | {f('cum_safety')} | {f('cum_utility')} | "
                     f"{f('mean_gap', 4)} | {f('final_gap', 4)} | {m['final_components']['mean']:.1f} |")
    if summary["paired_vs_reference"]:
        ref = summary["reference"]
        lines += ["", f"Paired differences, {ref} minus baseline (bootstrap 95% CI). "
                      "Reward: positive favours the reference. Gap: negative favours the reference.", "",
                  "| Baseline | Δ cum. reward | Δ mean gap |", "|---|---|---|"]
        for n, d in summary["paired_vs_reference"].items():
            r, g = d["cum_reward"], d["mean_gap"]
            lines.append(f"| {n} | {r['mean_diff']:.1f} [{r['ci_low']:.1f}, {r['ci_high']:.1f}] | "
                         f"{g['mean_diff']:.4f} [{g['ci_low']:.4f}, {g['ci_high']:.4f}] |")
    return "\n".join(lines) + "\n"


def run_experiment(config_path: str, out_dir: str, jobs: int = 1, seeds: Optional[List[int]] = None,
                   rounds: Optional[int] = None, t_off: Optional[int] = None) -> dict:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if rounds is not None:
        cfg["run"]["rounds"] = int(rounds)
    if t_off is not None:
        cfg["run"]["t_off"] = int(t_off)
    seeds = list(seeds if seeds is not None else cfg["run"]["seeds"])
    config_dir = os.path.dirname(os.path.abspath(config_path))
    os.makedirs(out_dir, exist_ok=True)

    policies = cfg["policies"]
    jobs_args = [(cfg, policies, config_dir, s) for s in seeds]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(run_seed, jobs_args))
    else:
        results = [run_seed(a) for a in jobs_args]

    for r in results:
        arrays = {f"{n}/{k}": v for n, t in r["policies"].items() for k, v in t.items()}
        np.savez_compressed(os.path.join(out_dir, f"seed_{r['seed']}.npz"), **arrays)
    summary = summarize(results, cfg["run"].get("reference", "CCLUB"))
    summary["arm_pool"] = results[0]["arm_pool"]
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(summary))
    return summary
