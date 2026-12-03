# Status: Post-Review `v4` Paper, `Qwen2.5-7B` Scale-Up, and Wave 1–3 Controls

Last updated: 2026-12-03

## Completed

### 1. Stock 7.6B `Qwen/Qwen2.5-7B` `MATH-500` ($N=500$, Zero Custom SFT)
- **Results:** `experiments/constant_nudge/results/qwen25_7b/pilot_math500/summary.json` & `extract_summary.json`
- **Static energy:** `mod_R2 = 0.8360` (rand `0.4850`), `resid_R2 = 0.1897` pooled / `0.1975` unweighted across all 28 layers (`q0=0.292, q1=0.106, q2=0.160, q3=0.232`; rand `0.0086` pooled / `0.0160` unweighted).
- **Causal ($N=500$; strictly disjoint held-out `N=476` matches within `±0.005`):**
  - `base = 0.412`, `rand = 0.402` ($p=0.661$), `resid_steer_all = 0.444`, `resid_steer_1.5 = 0.336`
  - **`static_mod_bias (1x) = 0.578`** (`+16.6 pts`, 79% of LoRA, $p=3.4\times 10^{-15}$)
  - **`100K Bias-Only GRPO (step 100) = 0.606`** (`+19.4 pts`, 92% of LoRA, $p=1.4\times 10^{-17}$)
  - **`full_lora (r=8) = 0.622`** (`+21.0 pts`, $p=2.6\times 10^{-18}$)
  - `full_minus_rand = 0.612`, `full_minus_resid_mean = 0.630`, **`cond_only = 0.630`** (`104%` — mutual redundancy!).

### 2. Wave 1 — Full Audit & Citation Verification
- Reconciled all 7 internal inconsistencies (`12%–42%` dense vs. `63.6%` SmolLM3; `leg_counting` s43 step 150 vs. final; `33×` step 50→100 and `44×` step 200; MATH `prefill_only = 27%`; exact per-condition McNemar $p$-values; random null `0.0001–0.0327`; unweighted/quartile $\Rres$).
- Verified strictly non-overlapping held-out accuracy slices (`[24:]` / `[32:]` / `[40:]`) across all 5 primary benchmarks — zero leakage.
- Verified every citation online and fixed `paper/references.bib` (`du2026fixedsae`, `sinii2025smallvectors`, `adila2026weight`, `qwen25technical2024`).

### 3. Wave 2 — All 5 Fast GPU Controls (`results/geometry/wave2_controls/`)
- **`ctrl1_full_minus_rand.json`:** `4B Full-FT arith`: `full=0.940`, `full-rand=0.920` ($p=0.39$) vs `full-36v=0.730` ($p=4.1\times 10^{-10}$ vs `full-rand`); `leg s43`: `0.795 → 0.785` ($p=0.75$) vs `0.650` ($p=3.5\times 10^{-6}$); `countdown`: `0.84 → 0.79` vs `0.67` ($p=0.012$); `MATH-500`: `0.674 → 0.666` vs `0.648` ($p=0.31$).
- **`ctrl2_sft_vs_stock_diff.json`:** RL static vs `(Stock − SFT)` mean cosine `+0.18–0.28` (`q3 = +0.41–0.51`), yet steering SFT Base with `(Stock − SFT)` lifts `leg_counting` only `0.395 → 0.470` raw (`0.445` norm-matched) vs `0.635` for `ModBias`.
- **`ctrl3_double_counting_check.json`:** `Base + resid_steer` overshoots Full RL mean layer shifts by **`1.52×–2.25×`** in upper layers (max `3.49×`, L2 err `0.964` leg / `0.836` MATH), whereas `Base + ModBias` has **zero overshoot** (`0.51×–0.67×`, L2 err `0.667` / `0.450`, cosine `0.817` / `0.929`).
- **`ctrl4_smollm3_prompt_control.json`:** Stock `SmolLM3-3B` `leg_counting`: baseline `0.275` → explicit running-sum prompt `0.535` → 2-shot running-sum prompt **`0.715`** (vs Bias-RL `0.435`, LoRA `1.000`).
- **`ctrl5_sft_trained_null.json`:** Matched 100-step SFT LoRA `r=8` (zero RL) on `leg_counting`: `full=0.805`, `mod_R2=0.8427`, `resid_R2=0.3424` (`unw=0.1233`), `ModBias=0.660`, `Resid=0.545`, upper-layer cosine vs GRPO **`q2=+0.700, q3=+0.761`** (`mean=+0.490`).

### 4. Wave 3 — `v4` Anonymous Manuscript, Figures, & Explainer
- Regenerated all 5 vector PDF figures (`paper/figures/fig1..fig5.pdf`) via `scripts/make_figures.py`.
- Rewrote and compiled `paper/main_short.tex` → `paper/main_short.pdf` (**16 pages, anonymous, 0 errors, 0 warnings, 0 overfull boxes, 0 buzzwords**), reframed around mutual redundancy, fixed $1\times$ reporting, case studies, motivating sketch, `Qwen2.5-7B`, and all 5 Wave 2 controls.
- Updated `notes/constant_nudge_explainer.html` with `Qwen2.5-7B`, Wave 2 controls, and `v4` framing (`node --check` valid).
