"""Causal Inference 101 — an interactive companion to the notebooks.

Tune the planted effect and the confounding strength and watch the naive
estimate flip sign, then watch the backdoor fixes snap it back. Toggle
adjusting for a collider and watch a spurious effect appear from nothing.

Run with:  make run   (or: uv run streamlit run app/streamlit_app.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.config import load_settings  # noqa: E402
from src.evaluation.comparison import confounding_sweep, run_estimators  # noqa: E402
from src.graphs.backdoor import describe  # noqa: E402
from src.scm.simulate import build  # noqa: E402
from src.visualisation import (  # noqa: E402
    plot_confounding_sweep,
    plot_dag,
    plot_estimates_vs_truth,
    plot_overlap,
    plot_simpsons,
)

st.set_page_config(page_title="Causal Inference 101", page_icon="🔀", layout="wide")
SETTINGS = load_settings()


@st.cache_data
def medical(effect: float, confounding: float, n: int, seed: int):
    s = SETTINGS.model_copy(deep=True)
    s.seed = seed
    return build("medical", settings=s, effect=effect, confounding=confounding, n=n)


@st.cache_data
def collider(k_strength: float, n: int, seed: int):
    s = SETTINGS.model_copy(deep=True)
    s.seed = seed
    return build("collider", settings=s, k_treat=k_strength, k_outcome=k_strength, n=n)


@st.cache_data
def sweep(effect: float, seed: int):
    s = SETTINGS.model_copy(deep=True)
    s.seed = seed
    s.scenarios.medical.effect = effect
    return confounding_sweep("medical", s)


st.title("🔀 Causal Inference 101")
st.caption(
    "Known-truth synthetic data. The planted treatment effect is positive in "
    "every subgroup — watch what the naive analysis does with it."
)

with st.sidebar:
    st.header("Knobs")
    effect = st.slider("Planted treatment effect (log-odds)", 0.0, 2.0, 1.0, 0.1)
    confounding = st.slider("Confounding strength (severity → treatment)", 0.0, 3.0, 2.2, 0.1)
    n = st.select_slider("Sample size", [1000, 2000, 4000, 8000], value=4000)
    seed = int(st.number_input("Seed", value=SETTINGS.seed, step=1))

ds = medical(effect, confounding, int(n), seed)
results = run_estimators(ds, n_boot=0)
naive = next(r for r in results if r.estimator == "naive")

tab1, tab2, tab3, tab4 = st.tabs(
    ["① Build-a-graph", "② The paradox", "③ Fix it", "④ Collider trap"]
)

with tab1:
    st.subheader("The naive estimate vs the truth you planted")
    c1, c2, c3 = st.columns(3)
    c1.metric("Planted truth (ATE)", f"{ds.true_ate:+.3f}")
    c2.metric("Naive estimate", f"{naive.ate:+.3f}", f"{naive.ate - ds.true_ate:+.3f} vs truth")
    flipped = (naive.ate < 0) and (ds.true_ate > 0)
    c3.metric("Sign flipped?", "YES — backwards" if flipped else "no")
    left, right = st.columns([1, 1])
    with left:
        st.pyplot(plot_dag(ds.graph, title="The assumed causal graph"))
    with right:
        st.pyplot(
            plot_confounding_sweep(
                sweep(effect, seed)["confounding"],
                sweep(effect, seed)["naive"],
                sweep(effect, seed)["adjusted"],
                ds.true_ate,
                title="Sign flip as confounding grows",
            )
        )
    st.json(describe(ds.graph))

with tab2:
    st.subheader("Helps in every subgroup, hurts overall")
    fig, data = plot_simpsons(ds)
    st.pyplot(fig)
    st.write(
        f"Within-stratum differences: Mild **{data['within_stratum_diff'][0]:+.3f}**, "
        f"Severe **{data['within_stratum_diff'][1]:+.3f}** (both positive), "
        f"but Overall **{data['within_stratum_diff'][2]:+.3f}**."
    )

with tab3:
    st.subheader("Adjust for the confounder and the truth returns")
    st.pyplot(
        plot_estimates_vs_truth(
            results, ds.true_ate, title="Every fix recovers the planted effect"
        )
    )
    from src.estimators.propensity import estimate_propensity  # noqa: E402

    ps = estimate_propensity(ds.observed(), ds.treatment, ds.confounders)
    st.pyplot(plot_overlap(ps, ds.observed()[ds.treatment].to_numpy(), title="Propensity overlap"))

with tab4:
    st.subheader("The control that hurts")
    k_strength = st.slider("Collider strength (T, Y → K)", 0.0, 4.0, 2.5, 0.25)
    cds = collider(k_strength, int(n), seed)
    adjust_k = st.checkbox("Adjust for the collider K", value=False)
    adj = ["collider"] if adjust_k else []
    cres = run_estimators(cds, adjust=adj, include=("naive", "stratification"), n_boot=0)
    st.pyplot(
        plot_estimates_vs_truth(
            cres,
            cds.true_ate,
            title=("Adjusting for K invents an effect" if adjust_k else "No adjustment: unbiased"),
        )
    )
    st.info(
        "The true effect is exactly zero. With no adjustment the randomized "
        "estimate is ~0. Tick the box and stratification manufactures a spurious "
        "effect from two independent causes."
    )
