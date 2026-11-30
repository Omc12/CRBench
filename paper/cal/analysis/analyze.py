#!/usr/bin/env python3
"""Every number in the CAL letter, recomputed from the per-query records.

    python paper/cal/analysis/analyze.py

Reads results/<model>/progress.jsonl (the 3,150 paired executions) and writes
paper/cal/analysis/cal_numbers.json.  Nothing is measured here.

Choices relative to the earlier manuscripts:
  * The two adaptive factorised configurations are excluded: their
    implementation has changed since these runs, so the records no longer
    describe it.  Five methods x two budgets x three models = 30 operating
    points remain.
  * Serving ratios are reported raw (no min(1, .) cap), as per-query
    geometric means against the same query's dense execution, so a method
    can show a benefit as well as a cost.
  * No composite score is formed; the axes are reported separately.
  * Headline accuracy excludes RULER variable tracking, on which the dense
    reference itself scores 0% on all three models; it is reported as a
    model check instead.
  * Accuracy carries 95% bootstrap intervals over queries (seeded).
  * VRAM correlations use only methods whose saving is physically realised.
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import statistics as st

from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(HERE, "cal_numbers.json")

MODELS = [("Gemma 4 E2B", "gemma4_e2b"), ("Gemma 4 E4B", "gemma4_e4b"),
          ("Qwen2.5 7B", "qwen2.5_7b")]
NAME = {"kivi_style_kv_quant": "KIVI", "kv_quant": "KIVI", "snapkv": "SnapKV",
        "streaming_llm": "StreamingLLM", "kv_merging": "KV-Merge",
        "low_rank_kv": "Low-Rank", "dense_fp16": "Dense"}
METHODS = ["KIVI", "Low-Rank", "SnapKV", "StreamingLLM", "KV-Merge"]
REALISED = {"SnapKV", "StreamingLLM", "KV-Merge"}       # cache physically shrinks
EXCLUDED = {"dkv_mid", "dkv_high"}
CHECK_TASK = "ruler_variable_tracking"
GPU_MIB = 12 * 1024        # RTX 4070 SUPER: 12 GiB
RNG_SEED = 20261130
N_BOOT = 10000


def load(slug):
    rows = []
    with open(os.path.join(REPO, "results", slug, "progress.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.extend(json.loads(line)["query_results"])
    return [r for r in rows if r["method_name"] not in EXCLUDED]


def gmean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(st.fmean(math.log(x) for x in xs)) if xs else float("nan")


def boot_ci(vals, rng):
    n = len(vals)
    means = sorted(st.fmean(rng.choices(vals, k=n)) for _ in range(N_BOOT))
    return 100 * means[int(0.025 * N_BOOT)], 100 * means[int(0.975 * N_BOOT) - 1]


def lowrank_basis_bytes(q):
    """Split Low-Rank's recorded footprint into coefficients and basis.

    Per head the adapter stores U (projected x r), S (r), V (r x d) and an exact
    recent window (w x d).  The basis S + V is metadata in the sense of this
    letter: it is needed to decode U and is amortised over the sequence.
    """
    md = q["metadata"]
    tr = md.get("transform") or {}
    if isinstance(tr, str) or "rank" not in tr:
        return 0.0
    r, d, w = tr["rank"], tr["head_dim"], tr["recent_window_exact"]
    proj = max(0, md["method_prompt_tokens"] - w)
    per_head = proj * r + r + r * d + w * d
    return md["algorithmic_bytes"] * (r + r * d) / per_head


def footprint(qs, method):
    dense = sum(q["dense_memory_bytes"] for q in qs)
    pay = sum(q["method_memory_bytes"] for q in qs)
    meta = sum(q["metadata"]["metadata_overhead_bytes"] for q in qs)
    if method == "Low-Rank":            # basis reclassified from payload to metadata
        basis = sum(lowrank_basis_bytes(q) for q in qs)
        pay, meta = pay - basis, meta + basis
    return dict(b_pay=16 * pay / dense, b_eff=16 * (pay + meta) / dense,
                meta_share=100 * meta / (pay + meta), saved=100 * (1 - (pay + meta) / dense))


def serving(qs):
    """Raw per-query ratios against the same query's dense run (geo. means)."""
    return dict(
        ttft_x=gmean(q["method_ttft_ms"] / q["dense_ttft_ms"] for q in qs),
        dec_x=gmean(q["method_decode_throughput"] / q["dense_decode_throughput"] for q in qs),
        peak_x=gmean(q["method_peak_vram_mb"] / q["dense_peak_vram_mb"] for q in qs),
        resident_x=gmean(q["metadata"]["method_resident_kv_bytes"]
                         / q["metadata"]["dense_resident_kv_bytes"] for q in qs),
        ttft_x_max=max(q["method_ttft_ms"] / q["dense_ttft_ms"] for q in qs),
    )


def main():
    rng = random.Random(RNG_SEED)
    out = {"models": {}, "pooled": {}}
    points = []                         # one per (model, method, budget)
    for label, slug in MODELS:
        rows = load(slug)
        assert all(r["status"] == "SUCCESS" for r in rows), slug
        by = collections.defaultdict(list)
        for r in rows:
            by[(NAME[r["method_name"]], r["budget_spec"])].append(r)
        dense = by[("Dense", 16.0)]
        mo = {"cells": {}, "n_queries": len({r["query_id"] for r in rows}),
              "contexts": sorted({r["context_length"] for r in rows})}

        # dense determinism: each query was run twice (once per budget sweep)
        dd = collections.defaultdict(list)
        for r in dense:
            dd[r["query_id"]].append(r["method_raw_score"])
        mo["dense_rerun_changed"] = sum(1 for v in dd.values() if len(set(v)) > 1)

        # weight baseline: absolute prefill peak minus peak-above-weights
        mo["weights_mib"] = st.median(
            r["metadata"]["method_peak_prefill_bytes"] / 2**20 - r["method_peak_vram_mb"]
            for r in dense)

        # per-task dense accuracy (model checks)
        tasks = collections.defaultdict(list)
        for r in dense:
            tasks[r["task_name"]].append(r["method_raw_score"])
        mo["dense_task_acc"] = {t: 100 * st.fmean(v) for t, v in tasks.items()}

        cells = {"Dense": dense}
        for m in METHODS:
            for b in (4.0, 8.0):
                cells[f"{m}@{int(b)}"] = by[(m, b)]
        for key, qs in cells.items():
            method = key.split("@")[0]
            main_q = [q for q in qs if q["task_name"] != CHECK_TASK]
            acc_vals = [q["method_raw_score"] for q in main_q]
            dense_vals = [q["dense_raw_score"] for q in main_q]
            c = dict(n=len(qs), n_main=len(main_q),
                     acc=100 * st.fmean(acc_vals), acc_ci=boot_ci(acc_vals, rng),
                     acc_all5=100 * st.fmean(q["method_raw_score"] for q in qs),
                     check_acc=100 * st.fmean(q["method_raw_score"] for q in qs
                                              if q["task_name"] == CHECK_TASK),
                     dense_acc=100 * st.fmean(dense_vals),
                     delta=100 * st.fmean(a - d for a, d in zip(acc_vals, dense_vals)),
                     both_fail=sum(1 for a, d in zip(acc_vals, dense_vals) if a == 0 and d == 0),
                     method_only_fail=sum(1 for a, d in zip(acc_vals, dense_vals) if a == 0 and d > 0),
                     **footprint(qs, method), **serving(qs))
            mo["cells"][key] = c
            if method != "Dense":
                points.append((label, method, int(key.split("@")[1]), c))

        # TTFT and peak by context length (Figure 3 and the capacity analysis)
        ctx = collections.defaultdict(lambda: collections.defaultdict(list))
        for (m, b), qs in by.items():
            for q in qs:
                ctx[f"{m}@{int(b)}" if m != "Dense" else "Dense"][q["context_length"]].append(q)
        mo["by_context"] = {}
        for key, d in ctx.items():
            mo["by_context"][key] = {}
            for L, qs in sorted(d.items()):
                mo["by_context"][key][str(L)] = dict(
                    ttft_x=gmean(q["method_ttft_ms"] / q["dense_ttft_ms"] for q in qs),
                    ttft_s=st.fmean(q["method_ttft_ms"] for q in qs) / 1e3,
                    dense_ttft_s=st.fmean(q["dense_ttft_ms"] for q in qs) / 1e3,
                    prefill_s=st.fmean(q["metadata"]["method_prefill_seconds"] for q in qs),
                    transform_s=st.fmean(q["metadata"]["method_compression_seconds"] for q in qs),
                    peak_above_w_mib=st.fmean(q["method_peak_vram_mb"] for q in qs),
                    abs_peak_mib=mo["weights_mib"] + max(q["method_peak_vram_mb"] for q in qs),
                    prompt_tokens=st.fmean(q["metadata"]["method_prompt_tokens"] for q in qs),
                )
        out["models"][label] = mo

    # ---- pooled statements over the 30 compressed operating points ----------
    P = out["pooled"]
    P["n_points"] = len(points)
    rho, p = spearmanr([c["saved"] for *_, c in points], [c["acc"] for *_, c in points])
    P["rho_saved_acc"] = (rho, p)
    rho, p = spearmanr([c["b_eff"] for *_, c in points], [c["ttft_x"] for *_, c in points])
    P["rho_beff_ttft"] = (rho, p)
    real = [pt for pt in points if pt[1] in REALISED]
    rho, p = spearmanr([c["b_eff"] for *_, c in real], [c["peak_x"] for *_, c in real])
    P["rho_beff_peak_realised"] = (rho, p, len(real))
    rho, p = spearmanr([c["b_eff"] for *_, c in real], [c["resident_x"] for *_, c in real])
    P["rho_beff_resident_realised"] = (rho, p, len(real))

    # spread at an identical 4-bit budget
    P["spread4"] = {}
    for label, _ in MODELS:
        accs = {m: out["models"][label]["cells"][f"{m}@4"]["acc"] for m in METHODS}
        lo, hi = min(accs, key=accs.get), max(accs, key=accs.get)
        P["spread4"][label] = dict(lo=lo, lo_acc=accs[lo], hi=hi, hi_acc=accs[hi],
                                   ratio=accs[hi] / accs[lo])

    # capacity analysis: does every large TTFT inflation coincide with the
    # absolute device allocation exceeding the 12 GiB card?
    cap = []
    for label, _ in MODELS:
        for key, d in out["models"][label]["by_context"].items():
            if key == "Dense":
                continue
            for L, v in d.items():
                cap.append(dict(model=label, cell=key, L=int(L), ttft_x=v["ttft_x"],
                                abs_peak_mib=v["abs_peak_mib"]))
    over = [c for c in cap if c["abs_peak_mib"] > GPU_MIB]
    big = [c for c in cap if c["ttft_x"] > 2.0]
    P["capacity"] = dict(gpu_mib=GPU_MIB, n_groups=len(cap), n_over=len(over),
                         n_big=len(big), big_and_over=sum(1 for c in big if c["abs_peak_mib"] > GPU_MIB),
                         over_and_big=sum(1 for c in over if c["ttft_x"] > 2.0),
                         max_ttft_x_under=max(c["ttft_x"] for c in cap if c["abs_peak_mib"] <= GPU_MIB),
                         groups=cap)

    # transform-time scaling: log-log slope of transform seconds vs prompt length
    P["transform_slope"] = {}
    for label, _ in MODELS:
        bc = out["models"][label]["by_context"]
        for m in METHODS:
            d = bc[f"{m}@4"]
            xs = [math.log(v["prompt_tokens"]) for v in d.values()]
            ys = [math.log(max(v["transform_s"], 1e-6)) for v in d.values()]
            mx, my = st.fmean(xs), st.fmean(ys)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
            P["transform_slope"][f"{label}|{m}"] = dict(
                slope=slope, t_min=min(v["transform_s"] for v in d.values()),
                t_max=max(v["transform_s"] for v in d.values()))

    # Low-Rank basis share by context (4-bit), for the metadata figure
    out["lowrank_basis_by_context"] = {}
    for label, slug in MODELS:
        per = collections.defaultdict(list)
        for q in load(slug):
            if NAME[q["method_name"]] == "Low-Rank" and q["budget_spec"] == 4.0:
                per[q["context_length"]].append(q)
        out["lowrank_basis_by_context"][label] = {
            str(L): 100 * sum(lowrank_basis_bytes(q) for q in qs)
            / sum(q["method_memory_bytes"] for q in qs)
            for L, qs in sorted(per.items())}

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
