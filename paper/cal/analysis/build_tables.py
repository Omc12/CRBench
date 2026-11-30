#!/usr/bin/env python3
"""Emit the CAL letter's results table from cal_numbers.json.

    python paper/cal/analysis/build_tables.py
"""
from __future__ import annotations

import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "tables")
D = json.load(open(os.path.join(HERE, "cal_numbers.json"), encoding="utf-8"))
MODELS = ["Gemma 4 E2B", "Gemma 4 E4B", "Qwen2.5 7B"]
METHODS = ["KIVI", "Low-Rank", "SnapKV", "StreamingLLM", "KV-Merge"]
REALISED = {"SnapKV", "StreamingLLM", "KV-Merge"}


def rng(vals, nd):
    lo, hi = min(vals), max(vals)
    a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
    return a if a == b else f"{a}--{b}"


def acc_cell(c):
    lo, hi = c["acc_ci"]
    return f"{c['acc']:.1f} {{\\scriptsize[{lo:.0f}, {hi:.0f}]}}"


def main():
    os.makedirs(OUT, exist_ok=True)
    L = [r"\begin{tabular}{@{}l c cc c ccc ccc ccc@{}}", r"\toprule",
         r" & & & & & \multicolumn{3}{c}{\textbf{Gemma 4 E2B}} & "
         r"\multicolumn{3}{c}{\textbf{Gemma 4 E4B}} & \multicolumn{3}{c}{\textbf{Qwen2.5 7B}} \\",
         r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}",
         r"\textbf{Method} & \textbf{Bits} & $b_{\mathrm{eff}}$ & Meta (\%) & Res.\,KV "
         r"& Acc.\ (\%) & TTFT & Dec. & Acc.\ (\%) & TTFT & Dec. & Acc.\ (\%) & TTFT & Dec. \\",
         r"\midrule"]
    for b in (4, 8):
        for m in METHODS:
            cs = [D["models"][mo]["cells"][f"{m}@{b}"] for mo in MODELS]
            res = rng([c["resident_x"] for c in cs], 2) + r"$\times$"
            if m not in REALISED:
                res = r"1.00$\times^{a}$"
            row = [m, str(b), rng([c["b_eff"] for c in cs], 2), rng([c["meta_share"] for c in cs], 1), res]
            for c in cs:
                row += [acc_cell(c), f"{c['ttft_x']:.2f}", f"{c['dec_x']:.2f}"]
            L.append(" & ".join(row) + r" \\")
        L.append(r"\midrule")
    cs = [D["models"][mo]["cells"]["Dense"] for mo in MODELS]
    row = ["Dense", "16", "16.00", "0.0", r"1.00$\times$"]
    for c in cs:
        row += [acc_cell(c), "1.00", "1.00"]
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "results_body.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote tables/results_body.tex")


if __name__ == "__main__":
    main()
