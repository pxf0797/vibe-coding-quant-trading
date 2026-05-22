"""Streamlit web app for ExitPipeline visualization + Overfitting Demo.

Launch: streamlit run src/app.py
"""
import pandas as pd
import streamlit as st
from src.datarecorder import ScenarioRunner, ScenarioResult
from src.visualize_plotly import build_figure, create_interactive
from src.visualize_animate import create_animation
from src.visualize import BLUE, ORANGE, GREEN, RED, GRAY
from src.datagen import overfit_trap_pair
from src.backtest.overfit_demo import (
    DummyStrategy, run_comparison, plot_overfit_comparison,
    animate_overfit_comparison, OverfitComparison,
)

st.set_page_config(
    page_title="Exit Pipeline Visualizer",
    page_icon="EXIT",
    layout="wide",
)


def _swatch(hex_color: str) -> str:
    return f"<span style='display:inline-block;width:14px;height:14px;background:{hex_color};border-radius:2px;margin-right:4px;vertical-align:middle;'></span>"


@st.cache_resource
def _load_result(name: str) -> ScenarioResult:
    runner = ScenarioRunner()
    mapping = {
        "1-Normal Take Profit": runner.run_scenario_1_normal,
        "2-Divergence Stop Loss": runner.run_scenario_2_divergence,
        "3-Emergency Exit": runner.run_scenario_3_emergency,
    }
    return mapping[name]()


def _render_exit_pipeline_tab() -> None:
    """Render the existing Exit Pipeline visualization."""
    st.title("Exit Pipeline — Dynamic Visualization")
    st.caption("K-line by K-line progression across 3 synchronized panels")

    # ── Sidebar ──
    st.sidebar.header("Controls")
    scenario_name = st.sidebar.selectbox(
        "Scenario",
        ["1-Normal Take Profit", "2-Divergence Stop Loss", "3-Emergency Exit"],
    )
    st.sidebar.markdown("---")
    st.sidebar.header("Legend")
    st.sidebar.markdown(
        f"{_swatch(BLUE)} Actual Price<br>"
        f"{_swatch(ORANGE)} Predicted Trajectory<br>"
        f"{_swatch(GREEN)} Confidence / Valley<br>"
        f"{_swatch(RED)} Exit / Threshold<br>"
        f"{_swatch(GRAY)} Reference Lines",
        unsafe_allow_html=True,
    )

    # ── Load data ──
    result = _load_result(scenario_name)

    # ── Metrics ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exit Action", result.exit_action.replace("_", " ").title() if result.exit_action else "hold")
    c2.metric("Total K-lines", result.total_ticks)
    c3.metric("Snapshot Price", f"${result.snapshot_price:.2f}")
    if result.exit_idx is not None:
        c4.metric("Exit at K-line", f"K-line #{result.exit_idx + 1}")
    else:
        c4.metric("Exit at K-line", "N/A")

    # ── Progress ──
    total = result.total_ticks
    if total > 0:
        frame_pct = st.slider("K-line Position", 1, total, 1,
                              help="Drag to jump to a specific K-line") / total
    else:
        frame_pct = 1.0
    st.progress(frame_pct)

    # ── Plotly Chart ──
    try:
        fig = build_figure(result, frame_duration=max(50, 1000 // 5))
        st.plotly_chart(fig, use_container_width=True, height=900)
    except Exception as e:
        st.warning(f"Plotly chart unavailable: {e}")

    # ── Data Table ──
    if st.checkbox("Show tick-level data"):
        df = pd.DataFrame([{
            "K-line": r.idx + 1,
            "Price": f"{r.price:.4f}",
            "Predicted": f"{r.predicted:.4f}",
            "Residual%": f"{r.residual_pct:+.3f}",
            "Confidence": f"{r.confidence:.3f}",
            "Decision": r.decision,
            "Reason": r.decision_reason,
        } for r in result.records])
        st.dataframe(df, use_container_width=True, height=400)

    # ── Export ──
    st.sidebar.markdown("---")
    st.sidebar.header("Export")
    if st.sidebar.button("Generate MP4 + HTML for this scenario"):
        with st.spinner("Generating..."):
            mp4 = create_animation(result)
            html = create_interactive(result)
            st.sidebar.success(f"MP4: {mp4}\nHTML: {html}")


def _render_overfit_tab() -> None:
    """Render the overfitting vs KPatch comparison."""
    st.title("Overfitting vs KPatch Anti-Overfitting")
    st.markdown("""
    This comparison exposes the deadliest trap in quantitative trading: **backtest overfitting**.

    - **Traditional backtest**: GA finds "optimal" parameters on complete historical data, Sharpe looks like **3.0+**
    - **KPatch backtest**: Same GA, but trained on randomly-shuffled K-line patches, Sharpe is **~1.5**

    **Switch to unseen test data (different time period):**
    - Traditional strategy's Sharpe plunges from 3.0+ to **negative** -- overfitting EXPOSED
    - Robust strategy (guided by KPatch) holds steady -- **true generalization**
    """)

    st.markdown("---")

    # ── Controls ───────────────────────────────────────────────────────
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        n_candles = st.slider("Candles per set", 50, 200, 100, 10,
                              help="Number of candles in train/test sets")
    with col_ctrl2:
        fast_ma = st.slider("Overfit fast MA", 1, 5, 2,
                            help="MA(2,5) exploits train-set periodic noise")
    with col_ctrl3:
        slow_ma = st.slider("Overfit slow MA", 3, 10, 5,
                            help="Tight window = overfit to train noise")

    # ── Run experiment ─────────────────────────────────────────────────
    if st.button("Run Overfitting Experiment", type="primary"):
        with st.spinner("Running comparison..."):
            train, test = overfit_trap_pair(n_candles)
            strategy = DummyStrategy(fast_ma=fast_ma, slow_ma=slow_ma)
            comp = run_comparison(train, test, strategy)

            # Store in session for persistence
            st.session_state["overfit_comp"] = comp
            st.session_state["overfit_chart"] = plot_overfit_comparison(comp)
            st.session_state["overfit_anim"] = animate_overfit_comparison(comp)

        st.success("Experiment complete!")

    # ── Display results ────────────────────────────────────────────────
    comp: OverfitComparison | None = st.session_state.get("overfit_comp")
    if comp is None:
        st.info("Click 'Run Overfitting Experiment' above to start.")
        return

    st.markdown("---")
    st.subheader("Key Metrics")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Overfit Ratio",
        f"{comp.overfit_ratio:.1f}x",
        delta="SEVERE" if comp.overfit_ratio > 2.0 else "OK",
        delta_color="inverse",
    )
    c2.metric("Traditional Train Sharpe", f"{comp.traditional_sharpe:.2f}")
    c3.metric("KPatch Train Sharpe", f"{comp.kpatch_sharpe:.2f}")
    c4.metric(
        "Test Sharpe (Overfit)",
        f"{comp.test_sharpe:.2f}",
        delta=f"Gap: {comp.traditional_sharpe - comp.test_sharpe:.1f}",
        delta_color="inverse",
    )
    c5.metric(
        "Test Sharpe (Robust)",
        f"{comp.robust_test_sharpe:.2f}",
        delta=f"vs KPatch predicted: {comp.kpatch_sharpe:.2f}",
    )

    # ── Overfit breakdown ──────────────────────────────────────────────
    st.markdown("---")
    st.subheader("What Happened?")

    if comp.overfit_ratio > 2.0:
        verdict = (
            f"The traditional backtest inflated the Sharpe ratio by **{comp.overfit_ratio:.1f}x**. "
            f"This is **SEVERE** overfitting. "
            f"The strategy appeared to have a Sharpe of **{comp.traditional_sharpe:.2f}** in backtest, "
            f"but KPatch correctly warned that the true Sharpe was closer to **{comp.kpatch_sharpe:.2f}**. "
            f"On unseen test data, the overfit strategy **crashed** to Sharpe **{comp.test_sharpe:.2f}**, "
            f"while a robust variant survived at **{comp.robust_test_sharpe:.2f}**."
        )
    else:
        verdict = (
            f"The overfit ratio is **{comp.overfit_ratio:.1f}x** -- within acceptable range. "
            f"The strategy appears reasonably robust."
        )
    st.markdown(verdict)

    # ── Visualization ──────────────────────────────────────────────────
    st.markdown("---")
    chart_path = st.session_state.get("overfit_chart", "")
    anim_path = st.session_state.get("overfit_anim", "")

    viz_col1, viz_col2 = st.columns(2)
    with viz_col1:
        st.subheader("Static Comparison Chart")
        if chart_path and Path(chart_path).exists():
            st.image(chart_path, use_container_width=True)
    with viz_col2:
        st.subheader("Animated Comparison (MP4)")
        if anim_path and Path(anim_path).exists():
            st.video(anim_path)
        else:
            st.info("Animation not available.")

    # ── Educational callout ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    **Why this works:**

    1. **Traditional backtest** lets the strategy see every K-line in order. The MA(2,5) crossover
       exploits low-frequency periodic noise in the train set, generating many profitable-looking
       trades. This is a **temporal dependency** -- the strategy learns "what came before" rather
       than "what predicts the future."

    2. **KPatch backtest** extracts event-triggered slices, shuffles them randomly, and
       concatenates. Temporal continuity is destroyed. The same MA(2,5) can no longer cheat by
       memorizing the sequence. Its weaker performance reveals the **true** predictive power.

    3. **Test validation** confirms KPatch's warning. The overfit parameters crash on unseen
       data with different noise characteristics. A robust strategy with wider MA windows
       generalizes far better.

    > *"If your backtest Sharpe looks too good to be true, it is."*
    """)


def main() -> None:
    """Main Streamlit app with tabs for different views."""
    tab1, tab2 = st.tabs([
        "Exit Pipeline Visualizer",
        "Overfitting vs KPatch",
    ])

    with tab1:
        _render_exit_pipeline_tab()

    with tab2:
        _render_overfit_tab()

    st.markdown("---")
    st.caption("Exit Pipeline Visualizer | `streamlit run src/app.py`")


if __name__ == "__main__":
    main()
