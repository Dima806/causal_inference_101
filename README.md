# Causal Inference 101: Your Model Has No Idea What Causes What

> The most accurate predictive model in the world cannot answer the one question the
> business actually asks — *"what happens if we change this?"* — because **prediction is
> about correlation and decisions are about cause.** This repo builds that gap from
> scratch on synthetic data where the true causal graph is known, watches an ordinary
> analysis report an effect that is the **exact opposite** of the truth (Simpson's
> paradox), and then fixes it with the real tools of causal inference — all in pure
> `numpy` / `statsmodels` on two CPU cores.

A hands-on, "101" portfolio project: **6 notebooks**, a small **`src/` library** built from
scratch, and a **Streamlit app**, runnable inside a 2-CPU / 8-GB GitHub Codespace with no GPU.

---

## The headline result

We generate medical data where a treatment **helps every kind of patient** — we planted that
effect. Sicker patients are both more likely to be treated and less likely to recover, so the
naive analysis reports the treatment **hurts**. Adjust for severity and the true positive effect
reappears. *Same data, same accuracy, opposite conclusion.*

![Simpson's paradox](outputs/figures/02_simpsons_paradox.png)

| Estimator | ATE (risk difference) | Recovers the planted truth? |
|---|---:|:---:|
| **Naive** (difference in means) | **−0.111** | ✗ — sign flipped |
| Stratification (backdoor) | +0.163 | ✓ |
| IPW (propensity) | +0.163 | ✓ |
| G-formula (outcome model) | +0.162 | ✓ |
| *Planted truth* | *+0.172* | — |

![Fixes recover the truth](outputs/figures/04_estimates_vs_truth.png)

And the counterintuitive warning — **"control for everything" is wrong.** In a scenario with a
*randomized* treatment and *no* true effect, adjusting for a **collider** (a common effect of
treatment and outcome) manufactures a spurious effect from nothing:

![Collider bias](outputs/figures/05_collider_bias.png)

---

## What's inside

| # | Notebook | What it shows |
|---|---|---|
| 01 | [Correlation Is Not the Question](notebooks/01_correlation_is_not_the_question.ipynb) | Prediction (`P(Y\|X)`) vs intervention (`P(Y\|do(X))`): an accurate model answering a causal question backwards. |
| 02 | [Simpson's Paradox From Scratch](notebooks/02_simpsons_paradox_from_scratch.ipynb) | **The showpiece.** Planted positive effect, naive analysis says negative, the paradox on one plot. |
| 03 | [The Confounder and the Backdoor](notebooks/03_the_confounder_and_the_backdoor.ipynb) | Name the confounder, state the backdoor criterion, watch the sign flip as confounding grows. |
| 04 | [Adjustment, Propensity, and the Fix](notebooks/04_adjustment_propensity_and_the_fix.ipynb) | Stratification, IPW, and the g-formula — all from scratch — recover the truth. |
| 05 | [Colliders, the Control That Hurts](notebooks/05_colliders_the_control_that_hurts.ipynb) | A "reasonable" control that *creates* bias; "control for everything" refuted. |
| 06 | [What You Can and Cannot Prove](notebooks/06_what_you_can_and_cannot_prove.ipynb) | What randomization buys you, the untestable assumption behind observational estimates, and the real Berkeley 1973 paradox. |

Every figure is saved to [`outputs/figures/`](outputs/figures) as a PNG and every number behind it to
[`outputs/data/`](outputs/data) as JSON.

---

## Quickstart

```bash
make setup       # install uv (if needed), sync deps, register the Jupyter kernel
make test        # 23 assertions: the sign flip, the recovery, the collider bias — all vs the planted truth
make notebooks   # execute all six notebooks in place (< 1 min total)
make run         # launch the Streamlit app
make ci          # what CI runs: sync + lint + test
```

The **Streamlit app** lets you tune the planted effect and confounding strength and watch the sign
flip live, then watch the fixes snap the estimate back — and toggle adjusting for a collider.

---

## How it works

Everything is measured against a **known truth**. Data comes from a structural causal model with
*shared-noise potential outcomes* `Y(0), Y(1)`, so the per-unit effect — and the ATE
`E[Y(1) − Y(0)]` — is fixed by construction, and `do(T=t)` is computable exactly. The estimators
are built by hand (`dowhy` is an optional cross-check only), and the headline claims are **asserted
in tests**, not just displayed.

```
config/settings.yaml      every knob: graphs, effect sizes, confounding strength, seeds
src/
  scm/        graph.py (the DAG) · simulate.py (the SCM) · interventions.py (do(X=x))
  estimators/ naive · stratification · propensity/IPW · regression_adjust (g-formula)
  graphs/     backdoor.py — confounder vs collider vs mediator; the backdoor criterion
  evaluation/ bias (estimate vs truth) · comparison (the harness + confounding sweep)
  visualisation.py  one consistent, colorblind-safe figure style + PNG/JSON writers
app/streamlit_app.py      build-a-graph · the paradox · fix it · the collider trap
tests/                    one asserted invariant per headline result
```

**Three planted scenarios** ship in the library: a medical treatment with a severity confounder
(the Simpson's-paradox classic), a marketing promotion with a continuous self-selection confounder
(a nice propensity-overlap picture), and a collider scenario (bias from nothing).

---

## Tech & constraints

Python 3.11+ · `numpy`, `scipy`, `pandas`, `statsmodels`, `scikit-learn`, `networkx` (the DAG),
`matplotlib`, `plotly`, `streamlit`, `pydantic` · optional `dowhy` to cross-check · managed with
`uv` · linted with `ruff`, type-checked with `ty`, tested with `pytest`. All open-source, CPU-only,
no GPU, no API keys. Each notebook runs in seconds on a 2-CPU / 8-GB Codespace.

---

## Related projects

Part of a series of hands-on data-science "101s" and "arenas" by [@Dima806](https://github.com/Dima806):

**Causal inference & ML**
- [causal_ml_101](https://github.com/Dima806/causal_ml_101) — Causal ML 101: what it is, and where (not) to use it.
- [modeling_causality_example](https://github.com/Dima806/modeling_causality_example) — catching causality when modeling: naive (XGBoost + SHAP) vs HMM, causal forests, and A/B tests.

**Experimentation — the gold standard**
- [ab_testing_lab](https://github.com/Dima806/ab_testing_lab) — several A/B testing methods compared via simulated A/A experiments (randomization is what makes the effect identifiable).
- [hypothesis_testing_arena](https://github.com/Dima806/hypothesis_testing_arena) — six ways to answer "are these two groups actually different?" on skewed, small, unequal-variance data.

**Causal questions in regression clothing**
- [marketing_mix_101](https://github.com/Dima806/marketing_mix_101) — marketing mix modeling: "what drove sales?" is a causal question dressed as a regression.
- [feature_engineering_arena](https://github.com/Dima806/feature_engineering_arena) — where adding the wrong feature can flip a coefficient's sign.
- [lead_scoring_arena](https://github.com/Dima806/lead_scoring_arena) — a causally coherent synthetic funnel where every prospect carries a *planted* true conversion propensity.

**Uplift's predictive cousins (future extensions here)**
- [customer_churn_prediction](https://github.com/Dima806/customer_churn_prediction) — predicting churn; uplift modeling is its causal sibling.
- [market_basket_arena](https://github.com/Dima806/market_basket_arena) — a hands-on tour of market basket analysis.

---

## References

- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Pearl, Glymour & Jewell (2016). *Causal Inference in Statistics: A Primer.* Wiley.
- Hernán, M. A. & Robins, J. M. (2020). *Causal Inference: What If.* Chapman & Hall/CRC.
- Rosenbaum & Rubin (1983). "The Central Role of the Propensity Score in Observational Studies." *Biometrika.*
- Bickel, Hammel & O'Connell (1975). "Sex Bias in Graduate Admissions: Data from Berkeley." *Science.*
- Simpson, E. H. (1951). "The Interpretation of Interaction in Contingency Tables." *JRSS-B.*

## License

[Apache-2.0](LICENSE)
