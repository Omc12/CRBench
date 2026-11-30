#!/usr/bin/env python3
"""Build the data package that accompanies the CAL letter.

    python paper/cal/make_artifact.py

Writes paper/cal/crbench_cal_artifact.zip containing exactly what the letter
uses: the per-query records (without the two excluded DKV configurations),
the SnapKV capture-ablation records, the analysis scripts, the derived
numbers, the figures and table, and the configs that produced the records.
"""
from __future__ import annotations

import json
import os
import subprocess
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "crbench_cal_artifact.zip")
EXCLUDED = {"dkv_mid", "dkv_high"}

README = """# CRBench CAL artifact

Data and scripts for "CRBench: Paired, Metadata-Charged Evaluation of KV-Cache
Compression" (IEEE Computer Architecture Letters submission).

Code commit: {commit}
Code repository: https://github.com/Omc12/CRBench

## Contents

records/<model>/progress.jsonl   Paired per-query records for Gemma 4 E2B,
                                 Gemma 4 E4B and Qwen2.5-7B-Instruct. One JSON
                                 line per (task, context) group; each holds
                                 `query_results`, one entry per method
                                 execution with its paired dense execution.
                                 The two DKV configurations were removed
                                 because the letter does not use them.
ablation_snapkv/                 Records and logs of the SnapKV capture
                                 ablation (captures copied vs. kept as views).
analysis/                        analyze.py, make_figures.py, build_tables.py,
                                 analyze_ablation.py and their outputs.
figures/, tables/                Exactly as included in the letter.
configs/                         The configs for the original sweep and the
                                 ablation.

## Record fields used by the letter

method_raw_score, dense_raw_score   task score in [0, 1] for each run
method_ttft_ms, dense_ttft_ms       time to first token, transform included
method/dense_decode_throughput      tokens per second after the first token
method/dense_peak_vram_mb           max torch allocation over prefill,
                                    transform and decode, minus the
                                    allocation right after weight load
dense_memory_bytes                  analytic FP16 cache size
method_memory_bytes                 analytic payload size
metadata.metadata_overhead_bytes    scales / zero points / indices
metadata.method_resident_kv_bytes   cache tensor bytes after the transform
metadata.method_prefill_seconds,
metadata.method_compression_seconds stage timings
metadata.method_peak_prefill_bytes  absolute peak allocation during prefill

## Reproduce the numbers and figures

    python analysis/analyze.py            # needs scipy
    python analysis/analyze_ablation.py
    python analysis/make_figures.py       # needs matplotlib
    python analysis/build_tables.py

The scripts expect the CRBench repository layout (results/<model>/...); run
them from a checkout of the commit above, or copy records/ to results/.
"""


def commit():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def filtered(path):
    lines = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["query_results"] = [q for q in rec["query_results"]
                                    if q["method_name"] not in EXCLUDED]
            lines.append(json.dumps(rec))
    return "\n".join(lines) + "\n"


def main():
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.md", README.format(commit=commit()))
        for slug in ("gemma4_e2b", "gemma4_e4b", "qwen2.5_7b"):
            z.writestr(f"records/{slug}/progress.jsonl",
                       filtered(os.path.join(REPO, "results", slug, "progress.jsonl")))
        abl = os.path.join(REPO, "benchmarks", "ablation_snapkv")
        for root, _, files in os.walk(abl):
            for f in files:
                if f.endswith((".jsonl", ".json", ".log", ".yaml", ".sh", ".md")):
                    p = os.path.join(root, f)
                    z.write(p, os.path.join("ablation_snapkv", os.path.relpath(p, abl)))
        for sub in ("analysis", "figures", "tables"):
            d = os.path.join(HERE, sub)
            for f in sorted(os.listdir(d)):
                if f.endswith((".py", ".json", ".pdf", ".png", ".tex")):
                    z.write(os.path.join(d, f), f"{sub}/{f}")
        for c in ("benchmarks/bench_gemma4_e2b_budget.yaml",
                  "benchmarks/bench_gemma4_e4b_budget.yaml",
                  "configs/bench_7b_budget.yaml"):
            z.write(os.path.join(REPO, c), "configs/" + os.path.basename(c))
    print("wrote", OUT, f"{os.path.getsize(OUT) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
