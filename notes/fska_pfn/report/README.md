# FSKA transfer report

`main.pdf` is a standalone LaTeX report on integrating flow-based spectral kernel attention (FSKA; Yang et al., arXiv:2610.30465) into the target-to-calibration attention of the tone B2 acoustic PFN. It covers the three completed experiments: [pilot](../pilot_b2_results.md), [selection](../selection_b2_results.md) and [token weight](../token_weight_b2_results.md). The report is a pure write-up: building it runs no training or evaluation.

| File | Content |
|---|---|
| `main.tex` | Report source. It inputs `tables/*.tex` and `generated/values.tex`, includes `figures/*.pdf`, and draws Figure 1 in TikZ. |
| `refs.bib` | Bibliography (natbib, `plainnat`). |
| `make_report_artifacts.py` | Builds every numerical figure and table from saved artifacts under `output/fska_pfn/`. |
| `build.sh` | Runs the generator, then `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`. It checks the log for undefined references and overfull boxes. |
| `figures/`, `tables/`, `generated/` | Generator outputs. `generated/key_numbers.txt` lists the full-precision values quoted in the prose, for checking. |
| `main.pdf` | Compiled report (26 pages). PDFs are ignored by git under the repository's `*.pdf` rule. |

## Rebuild

From the repository root (`/home/fer/tesis/sensor-agnostic-underwater-localization`):

```bash
notes/fska_pfn/report/build.sh                 # regenerate figures/tables, then build main.pdf
```

Or step by step:

```bash
PY=/home/fer/miniconda3/envs/torch/bin/python   # matplotlib 3.11; numpy
$PY notes/fska_pfn/report/make_report_artifacts.py
cd notes/fska_pfn/report
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The LaTeX build needs `tikz`, `natbib`, `cleveref`, `booktabs`, `tabularx` and `lmodern`. It does not use `siunitx`, which is not installed.

The test counts quoted in Section 4.2 come from running the three test files:

```bash
$PY -m unittest tests.test_spectral_attention tests.test_fska_integration tests.test_attn_selection   # 30 + 4 + 21 = 55
```

## Where each number comes from

All differences and intervals are the full-precision paired estimates written by `scripts/eval/paired_transits.py`: deployment bootstrap with 2,000 resamples and seed 0. They are rounded only when typeset. Paths below are relative to `output/fska_pfn/`.

| Report item | Generated file | Source artifacts |
|---|---|---|
| Figure 1 (architecture) | TikZ in `main.tex` | drawn from `src/models/ctxreg.py` (`embed_context`: deployment token written to position 0, encoded fixes after it) and `notes/fska_pfn/implementation.md`; no data |
| Figure 2 (six 40k arms) | `figures/fig_arms.pdf` | `b2_v2_selection/analysis/arms_vs_softmax.csv` (metric `diff_mae_h`, conditions `nominal`, `h1`) |
| Figure 3 (token-weight variants) | `figures/fig_token.pdf` | `b2_v3_token/analysis/token_vs_softmax.csv` (pooled over three checkpoints) and `token_vs_softmax_s{0,1,2}.csv` (single-checkpoint ticks) |
| Table 1 (paper results) | typed in `main.tex` | `/home/fer/tesis/SpectralKernelLearning.pdf`, at the sections and tables cited in the table |
| Tables 2, 6, 10, 11 (design, variant definitions, claims, tests) | typed in `main.tex` | `src/models/spectral_attn.py`, `src/models/ctxreg.py`, `tests/*.py`, the paper, and the tables below |
| Table 3 (six arms) | `tables/tab_arms_main.tex` | `b2_v2_selection/analysis/arms_vs_softmax.csv` |
| Table 4 (pairing and positivity controls) | `tables/tab_pairing.tex` | `generated/arms_vs_stationary.csv`, recomputed by the generator with `scripts/eval/paired_transits.py` from `b2_v2_selection/val/arms_{nominal,d0,h1,n0}/per_transit.npz` (analysis only); `b2_v2_selection/analysis/arms_vs_fska.csv` |
| Table 5 (selectivity, short) | `tables/tab_sel_short.tex` | `b2_v2_selection/analysis/selectivity_pilot_arms.csv`, `selectivity_new_arms.csv` |
| Table 7 (token variants) | `tables/tab_token_main.tex` | `b2_v3_token/analysis/token_vs_softmax.csv` |
| Table 8 (token steps) | `tables/tab_token_compare.tex` | `b2_v3_token/analysis/token_vs_{fixu,passdiag,passrest,pass}.csv` and their `_s{0,1,2}` versions |
| Table 9 (blocks) | `tables/tab_blocks_main.tex` | `b2_v3_token/analysis/token_blocks_vs_{softmax,fixu_b*,passrest_b*,passdiag_b*}.csv`; seed-0 columns from `b2_v2_selection/analysis/interv_blocks_softmax320.csv` |
| Table 12 (arm differences) | `tables/tab_arms_diffs.tex` | `b2_v2_selection/analysis/arms_vs_{softmax,uniform,fska}.csv` |
| Table 13 (uncertainty differences) | `tables/tab_arms_uncert.tex` | `b2_v2_selection/analysis/arms_vs_softmax.csv` |
| Table 14 (all arm metrics) | `tables/tab_arms_metrics.tex` | `b2_v2_selection/analysis/arms_vs_softmax.csv` |
| Table 15 (pilot controls) | `tables/tab_pilot_controls.tex` | `b2_v1/pilot/analysis/paired_context.csv` (foreign, empty) and `paired_last.csv` |
| Table 16 (all-block interventions) | `tables/tab_interv.tex` | `b2_v2_selection/analysis/interv_{softmax,softmax320,fska,stationary_rff,paired_offset,fska_scaled}.csv` |
| Table 17 (one-block interventions) | `tables/tab_interv_blocks.tex` | `b2_v2_selection/analysis/interv_blocks_{softmax,softmax320,fska}.csv` |
| Table 18 (selectivity, full) | `tables/tab_selectivity.tex` | same as Table 5 |
| Table 19 (flows) | `tables/tab_flow.tex` | `b2_v1/pilot/analysis/flow_shift.log` |
| Table 20 (spectral training log) | `tables/tab_spectral_log.tex` | `b2_v1/pilot/train/{stationary_rff,fska}/seed_0/spectral_log.csv`, `b2_v2_selection/train/{paired_offset,fska_scaled}/seed_0/spectral_log.csv` |
| Table 21 (token uncertainty, per seed) | `tables/tab_token_uncert.tex` | `b2_v3_token/analysis/token_vs_softmax.csv` |
| Table 22 (token steps per seed) | `tables/tab_token_seeds.tex` | `b2_v3_token/analysis/token_vs_{fixu,passdiag,passrest}_s{0,1,2}.csv` |
| Table 23 (blocks at h1) | `tables/tab_blocks_h1.tex` | as Table 9 |
| Table 24 (token-weight statistics) | `tables/tab_token_stats.tex` | `b2_v3_token/token_const.json` (constants and `_stats`) |
| Table 25 (budgets) | `tables/tab_budget.tex` | `b2_v1/pilot/logs/train_*.log`, `b2_v1/pilot/train/*/seed_0/train_log.csv`, `b2_v2_selection/logs/train_*.log`, `b2_v2_selection/train/*/seed_0/train_log.csv` |
| Baseline reproduction and smoke timing in the prose | `generated/values.tex` | `b2_v1/archive_check/results.csv`; `b2_v1/smoke/*/train_log.csv`, `b2_v1/logs/smoke_*.log` |

The acoustic-input description in §3.1 follows `data/acoustic_data_generator.py`: the channel transfer function is built on the 201-point grid, inverse-FFT'd to an impulse response, and the transmitted sinusoid is filtered through it, with noise added (the `filter` method). The PFN reads that noisy 201-sample record.

### Values not regenerated by the script

Two values in the prose are not regenerated:

- **Self-match diagnostic (Section 4.6).** The statement that calibration records used as reference queries give per-pass token weights 0.02–0.03 lower than the targets' (blocks 2 and 5, seed 0) comes from a diagnostic run during the experiment. Its output is recorded in `notes/fska_pfn/token_weight_b2_results.md` but was not saved as an artifact. Reproducing it would require a new evaluation run.
- **Test counts.** These come from running the tests (command above), not from the generator.
