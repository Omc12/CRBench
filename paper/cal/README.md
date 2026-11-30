# IEEE CAL letter: CRBench

`crbench_cal.tex` is the IEEE Computer Architecture Letters version. It uses
the IEEE Computer Society journal template (`IEEEtran`, `journal,compsoc`) and
is 4 pages including figures, tables and references, which is CAL's limit.

Every number is recomputed from `results/<model>/progress.jsonl`; nothing is
copied from the earlier ASPLOS/TMLR versions.

## Rebuild

```bash
cd paper/cal
python analysis/analyze.py        # -> analysis/cal_numbers.json
python analysis/make_figures.py   # -> figures/fig{1,2,3}_*.pdf
python analysis/build_tables.py   # -> tables/results_body.tex
../tmlr/tectonic.exe crbench_cal.tex
```

## Analysis choices (also stated in the letter)

- The two adaptive factorised configurations (DKV) are excluded: their
  implementation has changed since these runs.
- Serving ratios are raw per-query method/dense ratios (geometric means), with
  no `min(1, .)` cap. No composite score (S_res, S_sys, phi) is formed.
- Headline accuracy excludes RULER variable tracking (dense scores 0% on all
  three models) and carries 95% bootstrap intervals (seed 20261130, 10k
  resamples).
- VRAM correlations use only methods whose saving is physically realised
  (SnapKV, StreamingLLM, KV-Merge).
- Peak VRAM = max `torch.cuda.max_memory_allocated` over prefill, transform and
  decode, minus the allocation right after weight load.
- Low-Rank's basis and singular values are counted as metadata (they were
  folded into the payload before).
