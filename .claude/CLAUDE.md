# Project: causal_inference_101

> Agent guide for this repo. Read this before writing code, tests, or notebooks.
> Everything here is load-bearing — this project exists to be *correct*, not just to run.

---

## 1. What this is

Causal inference **from scratch** on **KNOWN-TRUTH synthetic data**: 6 notebooks + 1 Streamlit app
backed by a small `src/` library, all on a **2-CPU / 8 GB Codespace, CPU-only, no GPU**.

**Thesis.** The most accurate model answers a **correlation** question, `P(Y | X)`. Decisions are
**causal** questions, `P(Y | do(X))` — a distribution you never observed. These are different
distributions, so a flawless fit can carry a coefficient whose sign is the **opposite** of the true
effect, complete with a small p-value. The fix is not a better model; it is adjusting for the **right**
variable (the backdoor set) — **not** every variable (adjusting for a collider *adds* bias). The gold
standard is randomization; observational estimates are valid *only if* an untestable assumption holds.

**The showpiece (Simpson's paradox).** We build data where a treatment genuinely raises recovery for
**every** subgroup (we planted that effect). The naive analysis reports that it **hurts** — because
sicker patients were both more likely to be treated and less likely to recover, and the model cannot
separate the two. Adjust for severity → the planted positive effect reappears. *Same data, same
accuracy, opposite conclusion.*

Narrative build-up (notebook order is the argument — preserve it):
`correlation is not the question` → **Simpson's paradox from scratch (SHOWPIECE)** → `the confounder and
the backdoor` → `adjustment + propensity/IPW (the fix)` → `colliders (the control that HURTS)` →
`what you can and cannot prove`.

---

## 2. The one discipline that governs everything

**Every estimate is measured against a planted truth.** Data comes from a structural causal model (SCM)
whose effect we chose, so `do(T=t)` is computable exactly. No estimator is "done" until it is compared
to that truth, and the headline results are **asserted in tests**, not just displayed:

- the naive estimate **flips sign** under planted confounding (Simpson),
- stratification and IPW **recover** the planted effect within CI,
- adjusting for a **collider introduces** a spurious effect where there is none.

**Build the estimators from scratch** (numpy / statsmodels / closed form). `dowhy` is an *optional*,
keyless **cross-check only** — never the primary implementation, never a required dependency. If you
reach for a library that returns "the causal effect" as a black box, stop: the point is that the reader
sees *why* it works.

---

## 3. Stack & environment

- **Python 3.11+**, managed by **`uv`**. CPU-only. 2 cores, 8 GB. Datasets are thousands of rows;
  estimators are closed-form or logistic regressions — everything runs in **seconds**.
- **Runtime deps:** `numpy`, `scipy`, `pandas`, `statsmodels`, `scikit-learn`, `networkx` (the DAG),
  `matplotlib`, `plotly`, `streamlit`, `pydantic`, `pydantic-settings`, `pyyaml`.
- **Optional extra `dowhy`:** cross-check only (open-source, keyless).
- **Dev:** `pytest` (+`pytest-cov`), `ruff`, `ty`, `jupyter`, `ipykernel`, `nbconvert`, `nbclient`.
- All open-source. Nothing needs a GPU, an API key, or network access at runtime.

---

## 4. Repository layout

```
config/settings.yaml      Graphs, effect sizes, confounding strength, sample sizes, seeds (single source of knobs)
src/
  config.py               Load + validate settings.yaml via pydantic / pydantic-settings
  scm/
    graph.py              The causal DAG: nodes, edges, from scratch (networkx-backed)
    simulate.py           Structural causal model: sample data with a KNOWN effect
    interventions.py      do(X=x): the interventional distribution = the ground truth
  estimators/
    naive.py              Difference in means / raw regression — the biased answer
    stratification.py     Backdoor adjustment by subgroup, by hand
    propensity.py         Propensity score + IPW, from scratch
    regression_adjust.py  Outcome regression / g-formula (standardization)
  graphs/
    backdoor.py           Which variables to adjust for: confounder vs collider vs mediator
  evaluation/
    bias.py               Estimated effect vs the planted truth
    comparison.py         Harness across estimators (+ confounding_sweep)
  visualisation.py        Figure style + plots (DAG, Simpson bars, forest, sweep, overlap,
                          correlation-vs-causation) + save_fig / save_json / save_outputs
app/streamlit_app.py      Build-a-graph · paradox plot · fix-it · collider demo
notebooks/01..06          The narrative (see §8); run in place, outputs embedded
tests/                    One asserted invariant per headline result (see §7)
outputs/figures/          Generated PNGs      outputs/data/   Generated JSON
```

**Import convention:** the library is imported as `src.*` (e.g. `from src.scm.simulate import ...`).
It is a workspace package, not a distributed one — see `pyproject.toml` (`[tool.uv] package = false`,
pytest `pythonpath = ["."]`). Run notebooks, the app, and `pytest` **from the repo root**.

---

## 5. Data flow

`config/settings.yaml` → `config.py` (typed settings) → `scm/graph.py` (DAG) →
`scm/simulate.py` (data + planted effect) → `scm/interventions.py` (`do()` truth) →
`estimators/*` → `evaluation/bias.py` + `comparison.py` → notebooks / Streamlit / tests.

Single source of truth for every knob is `settings.yaml`. Do not hardcode effect sizes, confounding
strengths, sample sizes, or seeds in notebooks or the app — read them through `config.py`.

---

## 6. Causal concepts — the cheat-sheet you must not get wrong

These rules decide correctness. The default DS instinct ("control for everything") is **wrong** here.

| Role | Graph shape | Adjust for it? | Why |
|---|---|---|---|
| **Confounder** | common cause `T ← C → Y` | **YES** | blocks a backdoor path; ignoring it biases the effect and can flip its sign (Simpson) |
| **Collider** | common effect `T → K ← Y` | **NO** | conditioning on it *opens* a spurious path, manufacturing an effect from nothing |
| **Mediator** | on the path `T → M → Y` | **NO** (for total effect) | adjusting removes the indirect effect you want to keep |

- **Prediction vs causation:** prediction learns the observed joint `P(Y|X)`; causation needs the
  interventional `P(Y | do(T))`. Reading a regression coefficient as "the effect of T" is valid **only**
  when the adjusted set satisfies the backdoor criterion and the graph is right.
- **Backdoor criterion:** a set `Z` identifies the effect of `T` on `Y` if `Z` blocks every path from
  `T` to `Y` with an arrow *into* `T`, and `Z` contains **no descendant of `T`**. Adjust for such a `Z`.
- **Fixes (all from scratch):**
  - *Stratification* — estimate the effect within each level of the confounder, recombine (standardize).
  - *IPW* — model `P(T | C)` (propensity), weight each unit by `1 / P(T=t | C)` to build a
    pseudo-population where `T ⟂ C`. Prefer **stabilized** weights `P(T=t) / P(T=t | C)`; **check
    positivity/overlap** (propensities away from 0 and 1); **trim/clip** extreme weights and say so.
  - *Outcome regression / g-formula* — `E[Y | do(T=t)] = Σ_c E[Y | T=t, C=c] · P(C=c)` (standardization).
- **Randomization** makes `T` independent of **all** confounders, observed *and* unobserved — that is
  why the A/B test is the gold standard (links to the a/b-testing and marketing-mix projects).
- **Observational estimates** require **no-unmeasured-confounding**, which is **untestable**. State the
  assumption out loud for every observational estimate. Frame results as "valid IF the graph is right,"
  never as proof.

---

## 7. Scenarios (planted ground truth)

Defined in `settings.yaml`, each with a known true effect and tunable confounding:

- **Medical / severity** — the Simpson's-paradox classic: severity drives both treatment and recovery.
- **Marketing / self-selection** — a promotion with a self-selection confounder.
- **Collider** — treatment and outcome both cause a third variable; adjusting for it fabricates an effect.
- **Berkeley (optional notebook)** — reproduce the real admissions paradox from published aggregate
  counts only, to show the structure in the wild.

---

## 8. Notebooks

| # | File | Role |
|---|---|---|
| 01 | `01_correlation_is_not_the_question` | framing: prediction vs intervention; accurate model, causal question it cannot answer |
| 02 | `02_simpsons_paradox_from_scratch` | **SHOWPIECE**: planted + effect, naive says −; the reversal on one plot |
| 03 | `03_the_confounder_and_the_backdoor` | the diagnosis: the graph, the confounder, the backdoor criterion as a picture |
| 04 | `04_adjustment_propensity_and_the_fix` | the repair: stratification and IPW both recover the planted effect |
| 05 | `05_colliders_the_control_that_hurts` | the trap: adjusting for a collider creates bias; "control for everything" refuted |
| 06 | `06_what_you_can_and_cannot_prove` | randomization vs observational; name the untestable assumption |

Rules: each notebook runs **end-to-end in < 3 min** on 2 cores (`make notebooks` runs `--inplace`
with a 180 s/cell timeout, so outputs are embedded). Keep heavy logic in `src/`; notebooks orchestrate
and narrate. Each notebook opens with a path-bootstrap cell (walk up to the repo root, add to
`sys.path`) so `import src.*` works under nbconvert. Seed every draw. The notebook order **is** the
argument — don't reorder.

**Outputs convention:** every figure is a PNG in `outputs/figures/` and every number/table behind it a
JSON in `outputs/data/`, written via `viz.save_fig` / `viz.save_json` / `viz.save_outputs`. The six
notebooks currently produce **12 figures** (budget: keep it **≤ 19** total). Figure/JSON names are
`0N_<slug>`.

---

## 9. Coding conventions

- **From-scratch estimators** (§2). `dowhy` only behind the optional extra, only to cross-check.
- **Reproducibility:** all randomness seeded from `settings.yaml`; pass explicit `numpy` `Generator`s,
  never rely on global state. Given a seed, results are identical run to run.
- **Config:** read knobs through `config.py` (pydantic-validated). No magic numbers in notebooks/app.
- **Typing:** annotate public functions; `make typecheck` (`ty`) is clean.
- **Style:** `ruff` with `line-length = 99`; `make format` and `make check` are clean before you call a
  task done. Use `pathlib` for paths (ruff `PTH`).
- **Plots:** shared helpers in `visualisation.py` (matplotlib, one validated colorblind-safe style;
  color backs identity with position/labels, never hue alone). The forest plot colors each estimate
  **blue if its CI recovers the truth, red if it misses** — so "naive is wrong" and "collider adjustment
  is wrong" both read the same way. After generating a figure, **look at the PNG** and fix overlaps/tiny
  fonts before moving on.

---

## 10. Testing — asserted ground truth

`make test` must pass with **zero errors**. One invariant per headline result (see `tests/`):

- `test_scm.py` — simulated data matches the planted effect under `do()`.
- `test_simpson.py` — the naive estimate **flips sign** under planted confounding.
- `test_adjustment.py` — stratification **recovers** the true effect within CI.
- `test_ipw.py` — IPW **recovers** the true effect within CI.
- `test_collider.py` — adjusting for a collider **introduces** a spurious effect.

Assertions compare to the planted truth from the SCM, with tolerances/CIs — never to hardcoded "golden"
numbers that would hide a regression in the generator.

---

## 11. Commands (Makefile)

```
make setup      First-time: install uv if missing, uv sync --all-extras, register the Jupyter kernel
make sync       Re-sync dependencies
make lint       format + check + typecheck (ruff format, ruff check --fix, ty)
make test       pytest            make test-cov   pytest with coverage
make notebooks  execute all notebooks/0*.ipynb in place (180 s/cell timeout, outputs embedded)
make run        Streamlit app     make lab        JupyterLab
make ci         sync + lint + test (what CI runs)   make dev   lint + test (fast loop)
make clean      remove caches     make reset       clean + remove .venv
```

`src/`, `tests/`, and `app/` must exist for `lint`/`test` to run — they are created as the project is
built out (scaffold → SCM → estimators → notebooks → app).

---

## 12. Working style / token rules

- **Caveman mode: ON.** Terse, code-first replies; minimal prose. See `.claude/skills/caveman.md`
  (local, gitignored).
- Prefer editing `src/` over inlining logic in notebooks.
- `/compact` at notebook boundaries to keep context lean.

---

## 13. Definition of done

A change is done when: `make lint` and `make test` pass (zero errors); any new headline claim is
**asserted against the planted truth**; notebooks still run < 3 min each; every observational estimate
names its no-unmeasured-confounding assumption; estimators remain from-scratch (dowhy only cross-checks);
and nothing introduces a GPU, API-key, or network runtime dependency.
