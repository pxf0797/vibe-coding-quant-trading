"""Plotly Frame Animation — interactive HTML export.

Produces a self-contained HTML file with dark theme, candlestick overlay,
play/pause/speed controls, step navigation, exit jump, info panel,
and synchronized 3-panel view.
"""
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from src.datarecorder import ScenarioResult
from src.visualize import BLUE, ORANGE, GREEN, RED, GRAY

OUT_DIR = Path("charts")

# ── Unified brand colors (identical to visualize_animate.py) ─────────
CANDLE_GREEN = "#26a69a"
CANDLE_RED   = "#ef5350"
LIGHT_BLUE   = "#4da6ff"
LIGHT_ORANGE = "#ffa64d"
LIGHT_GREEN  = "#4dff4d"
LIGHT_GRAY   = "#9ca3af"

# Dark-theme specific
DARK_BG       = "#1a1a2e"
DARK_PANEL    = "#16213e"
DARK_GRID     = "#2a2a4a"
TEXT_COLOR    = "#e0e0e0"


def _rgba(hex_color: str, alpha: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _derive_ohlc(prices: list[float], noise_frac: float = 0.3) -> tuple:
    """Derive OHLC arrays from a flat price series."""
    N = len(prices)
    o, h, l, c = [], [], [], []
    for i, close in enumerate(prices):
        open_p = prices[i - 1] if i > 0 else close
        wick = abs(close - open_p) * noise_frac
        high = max(open_p, close) + max(wick, 0.02)
        low  = min(open_p, close) - max(wick, 0.02)
        o.append(open_p)
        h.append(high)
        l.append(low)
        c.append(close)
    return o, h, l, c


def build_figure(
    result: ScenarioResult,
    frame_duration: int = 200,
) -> go.Figure:
    """Build a Plotly Figure with animation frames.

    Use this from Streamlit or notebook environments.
    """
    records = result.records
    N = len(records)
    if N == 0:
        raise ValueError("No tick records to visualize")

    times = [r.idx for r in records]
    prices = [r.price for r in records]
    predicted_vals = [r.predicted for r in records]
    residuals = [r.residual_pct for r in records]
    confidences = [r.confidence for r in records]
    decisions = [r.decision for r in records]

    ohlc_o, ohlc_h, ohlc_l, ohlc_c = _derive_ohlc(prices)

    # Separate positive/negative residuals for dual-color bars
    pos_res, neg_res = [], []
    pos_x, neg_x = [], []
    for i, r in enumerate(residuals):
        if r >= 0:
            pos_x.append(times[i]); pos_res.append(r)
            neg_x.append(times[i]); neg_res.append(0)
        else:
            pos_x.append(times[i]); pos_res.append(0)
            neg_x.append(times[i]); neg_res.append(r)

    em_pct = result.emergency_divergence * 100
    thresh = result.no_recalc_threshold

    # ── Build subplots ────────────────────────────────────────────────
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.45, 0.25, 0.30],
        subplot_titles=(result.name, "Residual %", "Confidence"),
    )

    # ── Panel 1: Price trajectory ─────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=times[:1], y=prices[:1], mode="lines",
        name="Actual Price",
        line=dict(color=_rgba(LIGHT_BLUE), width=2.5),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=times[:1], y=predicted_vals[:1], mode="lines",
        name="Predicted",
        line=dict(color=_rgba(LIGHT_ORANGE), width=2, dash="dash"),
    ), row=1, col=1)

    # B2: Candlestick trace
    fig.add_trace(go.Candlestick(
        x=times[:1],
        open=ohlc_o[:1], high=ohlc_h[:1], low=ohlc_l[:1], close=ohlc_c[:1],
        name="OHLC",
        increasing=dict(line=dict(color=CANDLE_GREEN, width=1),
                        fillcolor=CANDLE_GREEN),
        decreasing=dict(line=dict(color=CANDLE_RED, width=1),
                        fillcolor=CANDLE_RED),
        whiskerwidth=0.3,
        showlegend=True,
    ), row=1, col=1)

    fig.add_hline(
        y=result.snapshot_price, line_dash="dot",
        line_color=_rgba(LIGHT_GRAY, 0.5),
        annotation_text=f"Snapshot={result.snapshot_price:.2f}",
        annotation_font=dict(color=TEXT_COLOR, size=10),
        row=1, col=1,
    )
    fig.add_hline(
        y=result.valley_price, line_dash="dot",
        line_color=_rgba(LIGHT_GREEN, 0.6),
        annotation_text=f"Valley={result.valley_price:.2f}",
        annotation_font=dict(color=TEXT_COLOR, size=10),
        row=1, col=1,
    )

    # Exit marker (price panel)
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="markers",
        marker=dict(color=RED, size=14, symbol="x-thin", line=dict(width=3)),
        name="Exit",
    ), row=1, col=1)

    # B4: Info panel — text trace positioned at top-right of price panel
    price_max = max(prices) * 1.02
    info_x = times[-1] * 0.98
    fig.add_trace(go.Scatter(
        x=[info_x], y=[price_max],
        mode="text",
        text=[" "],
        textposition="top right",
        textfont=dict(color=TEXT_COLOR, size=10, family="monospace"),
        showlegend=False, hoverinfo="none",
    ), row=1, col=1)

    # ── Panel 2: Residual % ───────────────────────────────────────────
    fig.add_trace(go.Bar(
        x=pos_x[:1], y=pos_res[:1],
        marker_color=_rgba(RED, 0.7),
        name="Residual +",
    ), row=2, col=1)
    fig.add_trace(go.Bar(
        x=neg_x[:1], y=neg_res[:1],
        marker_color=_rgba(LIGHT_GREEN, 0.7),
        name="Residual -",
    ), row=2, col=1)

    fig.add_hline(
        y=em_pct, line_dash="dash", line_color=_rgba(RED, 0.5),
        annotation_text=f"+{em_pct:.1f}%",
        annotation_font=dict(color=TEXT_COLOR, size=9),
        row=2, col=1,
    )
    fig.add_hline(
        y=-em_pct, line_dash="dash", line_color=_rgba(RED, 0.5),
        annotation_text=f"-{em_pct:.1f}%",
        annotation_font=dict(color=TEXT_COLOR, size=9),
        row=2, col=1,
    )
    fig.add_hline(y=0, line_color=_rgba(LIGHT_GRAY, 0.3), row=2, col=1)

    # Exit marker (residual panel)
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="markers",
        marker=dict(color=RED, size=12, symbol="x-thin", line=dict(width=2)),
        name="Exit", showlegend=False,
    ), row=2, col=1)

    # ── Panel 3: Confidence ───────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=times[:1], y=confidences[:1], mode="lines",
        name="Confidence",
        line=dict(color=_rgba(LIGHT_GREEN), width=2.5),
        fill="tozeroy", fillcolor=_rgba(LIGHT_GREEN, 0.15),
    ), row=3, col=1)

    fig.add_hline(
        y=thresh, line_dash="dash", line_color=_rgba(RED, 0.45),
        annotation_text=f"Threshold={thresh}",
        annotation_font=dict(color=TEXT_COLOR, size=9),
        row=3, col=1,
    )
    fig.add_hrect(
        y0=0, y1=thresh, line_width=0,
        fillcolor=_rgba(RED, 0.1), row=3, col=1,
    )

    # Exit marker (confidence panel)
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="markers",
        marker=dict(color=RED, size=12, symbol="x-thin", line=dict(width=2)),
        name="Exit", showlegend=False,
    ), row=3, col=1)

    # ── Build frames ──────────────────────────────────────────────────
    exit_idx = result.exit_idx
    frames = []
    for i in range(1, N + 1):
        # Determine if exit has been reached by this frame
        show_exit = exit_idx is not None and (i - 1) >= exit_idx
        ex = times[exit_idx] if show_exit else None
        ep = prices[exit_idx] if show_exit else None
        er = residuals[exit_idx] if show_exit else None
        ec = confidences[exit_idx] if show_exit else None

        info_text = (
            f"<b>Frame: {i}/{N}</b><br>"
            f"Price: {prices[i-1]:.2f}<br>"
            f"Residual: {residuals[i-1]:+.2f}%<br>"
            f"Confidence: {confidences[i-1]:.3f}<br>"
            f"Status: {decisions[i-1].upper()}"
        )

        frame_traces = [
            # 0: Actual price line
            go.Scatter(x=times[:i], y=prices[:i]),
            # 1: Predicted line
            go.Scatter(x=times[:i], y=predicted_vals[:i]),
            # 2: Candlestick (B2)
            go.Candlestick(
                x=times[:i],
                open=ohlc_o[:i], high=ohlc_h[:i],
                low=ohlc_l[:i], close=ohlc_c[:i],
                increasing=dict(line=dict(color=CANDLE_GREEN, width=1),
                                fillcolor=CANDLE_GREEN),
                decreasing=dict(line=dict(color=CANDLE_RED, width=1),
                                fillcolor=CANDLE_RED),
                whiskerwidth=0.3,
            ),
            # 3: Exit marker (price)
            go.Scatter(x=[ex] if ex is not None else [],
                       y=[ep] if ep is not None else []),
            # 4: Info panel text (B4)
            go.Scatter(
                x=[times[i - 1] * 0.95], y=[max(prices) * 0.99],
                mode="text",
                text=[info_text],
                textposition="top right",
                textfont=dict(color=TEXT_COLOR, size=10, family="PingFang SC, monospace"),
                showlegend=False, hoverinfo="none",
            ),
            # 5: Positive residual bars
            go.Bar(x=pos_x[:i], y=pos_res[:i]),
            # 6: Negative residual bars
            go.Bar(x=neg_x[:i], y=neg_res[:i]),
            # 7: Exit marker (residual)
            go.Scatter(x=[ex] if ex is not None else [],
                       y=[er] if er is not None else []),
            # 8: Confidence line
            go.Scatter(x=times[:i], y=confidences[:i]),
            # 9: Exit marker (confidence)
            go.Scatter(x=[ex] if ex is not None else [],
                       y=[ec] if ec is not None else []),
        ]
        frame_name = f"exit" if show_exit and i - 1 == exit_idx else str(i)
        frames.append(go.Frame(data=frame_traces, name=frame_name))

    fig.frames = frames

    # ── B3: More interactive controls ─────────────────────────────────
    exit_frame_name = str(exit_idx + 1) if exit_idx is not None else str(N)

    fig.update_layout(
        updatemenus=[
            # Row 1: Playback controls
            dict(
                type="buttons",
                direction="right",
                pad=dict(r=8, t=85),
                showactive=False,
                x=0.0, y=-0.02,
                xanchor="left", yanchor="top",
                buttons=[
                    dict(label="▶ Play", method="animate",
                         args=[None, dict(frame=dict(duration=frame_duration, redraw=True),
                                          fromcurrent=True, mode="afterall",
                                          transition=dict(duration=0))]),
                    dict(label="⏸ Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False),
                                            mode="immediate",
                                            transition=dict(duration=0))]),
                ],
            ),
            # Row 2: Speed selector
            dict(
                type="buttons",
                direction="right",
                pad=dict(r=8, t=45),
                showactive=True,
                active=0,
                x=0.0, y=-0.08,
                xanchor="left", yanchor="top",
                buttons=[
                    dict(label="1x", method="animate",
                         args=[None, dict(frame=dict(duration=200, redraw=True),
                                          fromcurrent=True, mode="afterall",
                                          transition=dict(duration=0))]),
                    dict(label="2x", method="animate",
                         args=[None, dict(frame=dict(duration=100, redraw=True),
                                          fromcurrent=True, mode="afterall",
                                          transition=dict(duration=0))]),
                    dict(label="5x", method="animate",
                         args=[None, dict(frame=dict(duration=40, redraw=True),
                                          fromcurrent=True, mode="afterall",
                                          transition=dict(duration=0))]),
                    dict(label="10x", method="animate",
                         args=[None, dict(frame=dict(duration=20, redraw=True),
                                          fromcurrent=True, mode="afterall",
                                          transition=dict(duration=0))]),
                ],
            ),
            # Row 3: Navigation buttons
            dict(
                type="buttons",
                direction="right",
                pad=dict(r=8, t=5),
                showactive=False,
                x=0.0, y=-0.14,
                xanchor="left", yanchor="top",
                buttons=[
                    dict(label="⏮ Start", method="animate",
                         args=[["1"], dict(frame=dict(duration=0, redraw=True),
                                           mode="immediate",
                                           transition=dict(duration=0))]),
                    dict(label="▶ Step", method="animate",
                         args=[["+1"], dict(frame=dict(duration=0, redraw=True),
                                            mode="immediate", fromcurrent=True,
                                            transition=dict(duration=0))]),
                    dict(label="◀ Step Back", method="animate",
                         args=[["-1"], dict(frame=dict(duration=0, redraw=True),
                                            mode="immediate", fromcurrent=True,
                                            transition=dict(duration=0))]),
                    dict(label="⏭ Jump to Exit", method="animate",
                         args=[[exit_frame_name],
                               dict(frame=dict(duration=0, redraw=True),
                                    mode="immediate",
                                    transition=dict(duration=0))]),
                ],
            ),
        ],
        sliders=[dict(
            active=0,
            steps=[dict(
                label=str(i + 1), method="animate",
                args=[[str(i + 1)], dict(frame=dict(duration=0, redraw=True),
                                         mode="immediate",
                                         transition=dict(duration=0))],
            ) for i in range(N)],
            transition=dict(duration=0),
            x=0.05, xanchor="left", y=-0.20, yanchor="top",
            len=0.9,
            currentvalue=dict(
                prefix="K-line ",
                visible=True,
                font=dict(color=TEXT_COLOR, size=12),
            ),
            pad=dict(t=40),
        )],
    )

    # ── B1: Dark theme ───────────────────────────────────────────────
    pio.templates.default = "plotly_dark"
    fig.update_layout(
        template="plotly_dark",
        height=900,
        hovermode="x unified",
        font=dict(family="PingFang SC, Arial, sans-serif", size=11, color=TEXT_COLOR),
        margin=dict(l=60, r=40, t=60, b=140),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_PANEL,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
            font=dict(color=TEXT_COLOR, size=10),
            bgcolor="rgba(0,0,0,0)",
        ),
        title=dict(
            text=result.name,
            font=dict(color=TEXT_COLOR, size=16),
        ),
    )

    # Axis labels & styling
    fig.update_xaxes(
        title_text="K-line Index", row=3, col=1,
        gridcolor=DARK_GRID, zerolinecolor=DARK_GRID,
        title_font=dict(color=TEXT_COLOR),
    )
    fig.update_yaxes(
        title_text="Price", row=1, col=1,
        gridcolor=DARK_GRID, zerolinecolor=DARK_GRID,
        title_font=dict(color=TEXT_COLOR),
    )
    fig.update_yaxes(
        title_text="Residual %", row=2, col=1,
        gridcolor=DARK_GRID, zerolinecolor=DARK_GRID,
        title_font=dict(color=TEXT_COLOR),
    )
    fig.update_yaxes(
        title_text="Confidence", row=3, col=1, range=[0, 1.05],
        gridcolor=DARK_GRID, zerolinecolor=DARK_GRID,
        title_font=dict(color=TEXT_COLOR),
    )

    # Subplot title styling
    for annotation in fig.layout.annotations:
        annotation.font.color = TEXT_COLOR

    return fig


def create_interactive(
    result: ScenarioResult,
    output: str | None = None,
    frame_duration: int = 200,
) -> Path:
    """Generate an interactive Plotly HTML file (self-contained).

    Args:
        result: ScenarioResult from ScenarioRunner.run_*()
        output: Output path. Default: charts/<scenario_name_slug>.html
        frame_duration: Milliseconds per animation frame (default 200ms)

    Returns:
        Path to the generated .html file.
    """
    OUT_DIR.mkdir(exist_ok=True)

    if output is None:
        slug = result.name.replace(" ", "_").replace("-", "_")
        output = str(OUT_DIR / f"{slug}_interactive.html")

    fig = build_figure(result, frame_duration=frame_duration)
    fig.write_html(
        output, include_plotlyjs=True, full_html=True,
        config={"displayModeBar": True, "responsive": True},
    )
    return Path(output)
