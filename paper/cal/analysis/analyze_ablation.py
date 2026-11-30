#!/usr/bin/env python3
"""Summarise the SnapKV capture ablation.

    python paper/cal/analysis/analyze_ablation.py

Reads benchmarks/ablation_snapkv/<run>/progress.jsonl and writes
paper/cal/analysis/ablation_numbers.json.  "views" is the original
integration (captures keep a view of the whole prefill chunk); "copied" is the
fix (captures are copied).  Both are paired with a dense run of the same query
in the same session.  Scores are also compared, query by query, with the
original sweep's SnapKV records, because the fix must not change selection.
"""
from __future__ import annotations

import collections
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ABL = os.path.join(REPO, "benchmarks", "ablation_snapkv")
GPU_MIB = 12 * 1024
RUNS = {"Gemma 4 E4B": ("gemma4_e4b", "e4b_fixed", "e4b_views"),
        "Qwen2.5 7B": ("qwen2.5_7b", "qwen7b_fixed", "qwen7b_views")}


def load(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.extend(json.loads(line)["query_results"])
    return rows


def gmean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(st.fmean(math.log(x) for x in xs)) if xs else float("nan")


def weights_mib(rows):
    dense = [r for r in rows if r["method_name"].startswith("dense")]
    return st.median(r["metadata"]["method_peak_prefill_bytes"] / 2**20 - r["method_peak_vram_mb"]
                     for r in dense)


def summarise(rows, w):
    by = collections.defaultdict(list)
    for r in rows:
        if r["method_name"].startswith("dense"):
            continue
        by[(r["budget_spec"], r["context_length"])].append(r)
    out = {}
    for (b, L), qs in sorted(by.items()):
        out[f"{int(b)}@{L}"] = dict(
            n=len(qs),
            ttft_x=gmean(q["method_ttft_ms"] / q["dense_ttft_ms"] for q in qs),
            ttft_s=st.fmean(q["method_ttft_ms"] for q in qs) / 1e3,
            dense_ttft_s=st.fmean(q["dense_ttft_ms"] for q in qs) / 1e3,
            prefill_s=st.fmean(q["metadata"]["method_prefill_seconds"] for q in qs),
            transform_s=st.fmean(q["metadata"]["method_compression_seconds"] for q in qs),
            peak_mib=st.fmean(q["method_peak_vram_mb"] for q in qs),
            dense_peak_mib=st.fmean(q["dense_peak_vram_mb"] for q in qs),
            abs_peak_gib=(w + max(q["method_peak_vram_mb"] for q in qs)) / 1024,
            dec_x=gmean(q["method_decode_throughput"] / q["dense_decode_throughput"] for q in qs),
            acc=100 * st.fmean(q["method_raw_score"] for q in qs),
            dense_acc=100 * st.fmean(q["dense_raw_score"] for q in qs),
        )
    return out


def main():
    out = {}
    for model, (slug, fixed, views) in RUNS.items():
        orig = {(q["query_id"], q["budget_spec"]): q["method_raw_score"]
                for q in load(os.path.join(REPO, "results", slug, "progress.jsonl"))
                if q["method_name"] == "snapkv"}
        mo = {}
        for tag, run in (("copied", fixed), ("views", views)):
            rows = load(os.path.join(ABL, run, "progress.jsonl"))
            if not rows:
                continue
            w = weights_mib(rows)
            mo[tag] = dict(weights_gib=w / 1024, cells=summarise(rows, w))
            pairs = [(q["method_raw_score"], orig[(q["query_id"], q["budget_spec"])])
                     for q in rows if not q["method_name"].startswith("dense")
                     and (q["query_id"], q["budget_spec"]) in orig]
            mo[tag]["score_match"] = dict(n=len(pairs), same=sum(a == b for a, b in pairs))
        out[model] = mo
    out["gpu_gib"] = GPU_MIB / 1024
    path = os.path.join(HERE, "ablation_numbers.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for model, mo in out.items():
        if model == "gpu_gib":
            continue
        for tag, d in mo.items():
            print(model, tag, f"weights {d['weights_gib']:.2f} GiB", d["score_match"])
            for k, c in d["cells"].items():
                print(f"   {k:>9} n={c['n']:2d} ttft {c['ttft_x']:6.2f}x ({c['ttft_s']:7.2f}s vs {c['dense_ttft_s']:6.2f}s)"
                      f" prefill {c['prefill_s']:7.2f}s peak {c['peak_mib']:6.0f} MiB (dense {c['dense_peak_mib']:6.0f})"
                      f" abs {c['abs_peak_gib']:5.2f} GiB dec {c['dec_x']:.2f} acc {c['acc']:.1f}/{c['dense_acc']:.1f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
