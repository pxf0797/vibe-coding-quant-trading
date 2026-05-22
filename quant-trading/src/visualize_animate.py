"""Matplotlib FuncAnimation — offline MP4/GIF export.

Produces a 3-panel synchronized animation showing K-line-by-K-line
progression with candlestick overlay, background bands, event annotations,
multi-layer pulse, and title/end cards.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.patches import Rectangle
import numpy as np
from src.datarecorder import ScenarioResult
from src.visualize import BLUE, ORANGE, GREEN, RED, GRAY

OUT_DIR = Path("charts")

# ── Unified brand colors ─────────────────────────────────────────────
CANDLE_GREEN = "#26a69a"
CANDLE_RED   = "#ef5350"
BAND_GREEN   = "#b7e4c7"
BAND_GRAY    = "#d1d5db"
BAND_BLUE    = "#bfdbfe"
BAND_YELLOW  = "#fde68a"
PULSE_ORANGE = "#f97316"
ANNOT_BLUE   = "#3b82f6"
ANNOT_GRAY   = "#6b7280"
ANNOT_ORANGE = "#f59e0b"
ANNOT_RED    = "#dc2626"
ANNOT_GREEN  = "#16a34a"


# ── Helpers ───────────────────────────────────────────────────────────

def _derive_ohlc(prices: list[float], noise_frac: float = 0.3) -> tuple:
    """Derive OHLC arrays from a flat price series.

    open  = price[t-1]  (or price[t] for t=0)
    close = price[t]
    high  = max(open, close) + noise
    low   = min(open, close) - noise
    """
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


def _event_frames(result: ScenarioResult) -> dict:
    """Compute the frame index for each annotation event.

    Returns dict with keys: entry, snapshot_freeze, anomaly, emergency, take_profit, stop_loss
    Values are frame indices (int) or None.
    """
    records = result.records
    events: dict[str, int | None] = {
        "entry": 0,
        "snapshot_freeze": 1 if len(records) > 1 else None,
        "anomaly": None,
        "emergency": None,
        "take_profit": None,
        "stop_loss": None,
    }
    for r in records:
        if abs(r.residual_pct) > 2.0:
            events["anomaly"] = r.idx
            break
    if result.exit_idx is not None:
        action = result.exit_action.lower()
        if "emergency" in action:
            events["emergency"] = result.exit_idx
        elif "take_profit" in action:
            events["take_profit"] = result.exit_idx
        elif "stop_loss" in action:
            events["stop_loss"] = result.exit_idx
    return events


def _annotation_alpha(frame: int, event_frame: int, duration: int = 6) -> float:
    """Compute fade-in/fade-out alpha for an annotation.

    Peak alpha=1.0 reached at offset=2, then decays to 0 by offset=duration.
    """
    if frame < event_frame:
        return 0.0
    offset = frame - event_frame
    if offset >= duration:
        return 0.0
    if offset < 2:
        return (offset + 1) / 2.0  # 0.5 → 1.0
    return max(0.0, 1.0 - (offset - 2) / (duration - 2))


# ── Main entry ────────────────────────────────────────────────────────

def create_animation(
    result: ScenarioResult,
    output: str | None = None,
    fps: int = 5,
    dpi: int = 150,
    fmt: str = "mp4",
) -> Path:
    """Generate an MP4/GIF animation from scenario tick records.

    Args:
        result: ScenarioResult from ScenarioRunner.run_*()
        output: Output path. Default: charts/<scenario_name_slug>.mp4
        fps: Frames per second (default 5, ~200ms per K-line)
        dpi: Output resolution
        fmt: "mp4" (FFMpegWriter) or "gif" (PillowWriter)

    Returns:
        Path to the generated file.
    """
    OUT_DIR.mkdir(exist_ok=True)

    records = result.records
    N = len(records)
    if N == 0:
        raise ValueError("No tick records to animate")

    if output is None:
        slug = result.name.replace(" ", "_").replace("-", "_")
        output = str(OUT_DIR / f"{slug}_animated.{fmt}")

    times = [r.idx for r in records]
    prices = [r.price for r in records]
    predicted = [r.predicted for r in records]
    residuals = [r.residual_pct for r in records]
    confidences = [r.confidence for r in records]
    decisions = [r.decision for r in records]

    # Derive OHLC for candlestick overlay
    ohlc_o, ohlc_h, ohlc_l, ohlc_c = _derive_ohlc(prices)

    exit_idx = result.exit_idx
    events = _event_frames(result)

    # Title / intro / outro text
    title_text = result.name
    params_text = (
        f"P₀={result.snapshot_price:.2f}  "
        f"Valley={result.valley_price:.2f}  "
        f"Thresh={result.no_recalc_threshold}  "
        f"Emerg={result.emergency_divergence*100:.1f}%"
    )
    intro_frames = 5
    outro_frames = 8
    total_frames = N + outro_frames  # intro is absorbed in first N, outro extends past N

    em_pct = result.emergency_divergence * 100
    thresh = result.no_recalc_threshold

    # ── Build figure ──────────────────────────────────────────────
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(12, 9),
        gridspec_kw={"height_ratios": [3, 1.5, 1.5]},
    )
    fig.patch.set_facecolor("#f8f9fa")
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#ffffff")

    # ── Panel 1: Price trajectory ─────────────────────────────────
    ax1.set_ylabel("Price", fontsize=10)
    ax1.set_title(result.name, fontweight="bold", fontsize=12)
    ax1.axhline(result.snapshot_price, color=GRAY, linestyle=":", linewidth=1,
                label=f"Snapshot P₀={result.snapshot_price:.2f}")
    ax1.axhline(result.valley_price, color=GREEN, linestyle=":", linewidth=1,
                label=f"Valley={result.valley_price:.2f}")
    ax1.grid(True, alpha=0.3)

    # -- Background bands (A2) --
    ylim_top = max(prices) * 1.02
    ylim_bot = min(prices) * 0.98
    ax1.fill_between(times, result.snapshot_price, ylim_top,
                     alpha=0.06, color=BAND_GREEN, zorder=0)
    ax1.fill_between(times, result.valley_price, result.snapshot_price,
                     alpha=0.04, color=BAND_GRAY, zorder=0)
    ax1.fill_between(times, ylim_bot, result.valley_price,
                     alpha=0.05, color=BAND_BLUE, zorder=0)

    # Price lines
    (line_price,) = ax1.plot([], [], color=BLUE, linewidth=2.0, label="Actual", zorder=5)
    (line_pred,) = ax1.plot([], [], color=ORANGE, linestyle="--", linewidth=1.8,
                            label="Predicted", zorder=4)
    (exit_scatter,) = ax1.plot([], [], color=RED, marker="X", markersize=16,
                               markeredgewidth=2, zorder=20)

    # Candlestick artist containers
    candle_rects: list[Rectangle] = []
    wick_lines: list = []

    # Pulse circle tracking
    pulse_patches: list = []

    # ── Panel 2: Residual % ───────────────────────────────────────
    ax2.set_ylabel("Residual %", fontsize=10)
    ax2.axhline(0, color=GRAY, linestyle="-", linewidth=0.5)
    ax2.axhline(em_pct, color=RED, linestyle="--", linewidth=1,
                label=f"Emergency ±{em_pct:.1f}%")
    ax2.axhline(-em_pct, color=RED, linestyle="--", linewidth=1)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7)

    bar_container = ax2.bar(times, residuals, width=0.8, alpha=0.0, color=GRAY)
    (exit_bar,) = ax2.plot([], [], color=RED, marker="X", markersize=14,
                           markeredgewidth=2, zorder=20)

    # ── Panel 3: Confidence ───────────────────────────────────────
    ax3.set_ylabel("Confidence", fontsize=10)
    ax3.set_xlabel("K-line Index", fontsize=10)
    ax3.axhline(thresh, color=RED, linestyle="--", linewidth=1,
                label=f"Threshold={thresh}")
    ax3.fill_between([0, N], 0, thresh, alpha=0.06, color=RED)
    # A2 confidence bands
    ax3.fill_between([0, N], 0.5, 1.05, alpha=0.05, color=BAND_GREEN, zorder=0,
                     label="_nolegend_")
    ax3.fill_between([0, N], 0.3, 0.5, alpha=0.05, color=BAND_YELLOW, zorder=0,
                     label="_nolegend_")
    ax3.fill_between([0, N], 0, 0.3, alpha=0.06, color=RED, zorder=0,
                     label="_nolegend_")
    ax3.set_ylim(0, 1.05)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left", fontsize=7)

    (line_conf,) = ax3.plot([], [], color=GREEN, linewidth=2.0, label="Confidence")
    conf_fill = ax3.fill_between([], [], 0, alpha=0.12, color=GREEN)
    (exit_conf_dot,) = ax3.plot([], [], color=RED, marker="X", markersize=14,
                                markeredgewidth=2, zorder=20)

    # ── Figure-level elements ─────────────────────────────────────
    progress_text = fig.text(0.5, 0.012, "", ha="center", fontsize=9, color=GRAY)

    # Title card placeholder (A5)
    title_card = fig.text(0.5, 0.55, "", ha="center", va="center",
                          fontsize=16, fontweight="bold", color="#1e293b", alpha=0.0,
                          transform=fig.transFigure)

    # End card placeholder (A5)
    end_card = fig.text(0.5, 0.55, "", ha="center", va="center",
                        fontsize=16, fontweight="bold", color="#1e293b", alpha=0.0,
                        transform=fig.transFigure)

    # Set initial x-range
    for ax in (ax1, ax2, ax3):
        ax.set_xlim(-1, N + 4)

    plt.tight_layout(rect=[0, 0.03, 1, 1])

    # ── Annotation definitions (A3) ───────────────────────────────
    annotation_specs = [
        ("[ENTRY]", ANNOT_BLUE, "entry", 6),
        ("[SNAPSHOT] Freeze", ANNOT_GRAY, "snapshot_freeze", 5),
        ("[ANOMALY] Residual >2%", ANNOT_ORANGE, "anomaly", 7),
        ("!!! EMERGENCY EXIT !!!", ANNOT_RED, "emergency", 8),
        ("[TAKE PROFIT]", ANNOT_GREEN, "take_profit", 7),
        ("[STOP LOSS]", ANNOT_RED, "stop_loss", 7),
    ]

    # ── Update function ───────────────────────────────────────────
    def _update(frame: int):
        """Update all artists for frame index."""
        nonlocal candle_rects, wick_lines, pulse_patches

        # Outro phase: frame >= N triggers the end-card freeze
        if frame >= N:
            # Freeze visuals at last tick, show end card
            actual_frame = N - 1
            outro_offset = frame - N
        else:
            actual_frame = frame
            outro_offset = -1

        x_slice = times[:actual_frame + 1]

        # --- Panel 1: Price lines ---
        line_price.set_data(x_slice, prices[:actual_frame + 1])
        line_pred.set_data(x_slice, predicted[:actual_frame + 1])
        ax1.relim()
        ax1.autoscale_view(scaley=False)

        # --- A1: Candlestick overlay ---
        # Remove previous candle artists
        for rect in candle_rects:
            rect.remove()
        for wick in wick_lines:
            wick.remove()
        candle_rects.clear()
        wick_lines.clear()

        body_width = 0.5
        for j in range(actual_frame + 1):
            o, h, l, c = ohlc_o[j], ohlc_h[j], ohlc_l[j], ohlc_c[j]
            color = CANDLE_GREEN if c >= o else CANDLE_RED
            body_h = abs(c - o) or 0.001
            body_bottom = min(o, c)
            rect = Rectangle(
                (times[j] - body_width / 2, body_bottom),
                body_width, body_h,
                facecolor=color, edgecolor=color,
                linewidth=0.5, alpha=0.85, zorder=3,
            )
            ax1.add_patch(rect)
            candle_rects.append(rect)
            w = ax1.plot(
                [times[j], times[j]], [l, h],
                color=color, linewidth=0.7, alpha=0.6, zorder=2,
            )
            wick_lines.extend(w)

        # --- Panel 2: Residual bars ---
        for j, (bar, r) in enumerate(zip(bar_container, residuals)):
            bar.set_alpha(0.0)
            if j <= actual_frame:
                magnitude = abs(r) / max(em_pct, 0.01)
                alpha = 0.15 + 0.7 * min(magnitude, 1.0)
                bar.set_color(RED if r > 0 else GREEN)
                bar.set_alpha(alpha)
        exit_bar.set_data([], [])

        # --- Panel 3: Confidence ---
        line_conf.set_data(x_slice, confidences[:actual_frame + 1])
        for coll in ax3.collections:
            coll.remove()
        xs = np.array(x_slice)
        ys = np.array(confidences[:actual_frame + 1])
        if len(xs) > 1:
            ax3.fill_between(xs, 0, ys, alpha=0.12, color=GREEN)
        # Re-apply confidence bands (fill_between creates collections)
        ax3.fill_between([0, N], 0.5, 1.05, alpha=0.05, color=BAND_GREEN, zorder=0)
        ax3.fill_between([0, N], 0.3, 0.5, alpha=0.05, color=BAND_YELLOW, zorder=0)
        ax3.fill_between([0, N], 0, 0.3, alpha=0.06, color=RED, zorder=0)
        ax3.fill_between([0, N], 0, thresh, alpha=0.06, color=RED)
        exit_conf_dot.set_data([], [])

        # --- Progress ---
        pct = (actual_frame + 1) / N * 100
        progress_text.set_text(f"K-line {actual_frame + 1}/{N}  ({pct:.1f}%)")

        # --- A3: Event annotations ---
        for text, color, event_key, duration in annotation_specs:
            ef = events.get(event_key)
            if ef is None:
                continue
            alpha = _annotation_alpha(frame, ef, duration)
            if alpha <= 0.01:
                continue

            if event_key == "emergency":
                # Centered large text for emergency
                ax1.annotate(
                    text, xy=(0.5, 0.5), xycoords="axes fraction",
                    ha="center", va="center", fontsize=22, fontweight="bold",
                    color=color, alpha=alpha,
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="white",
                              edgecolor=color, alpha=alpha * 0.9),
                    zorder=100,
                )
            else:
                # Side annotation with arrow
                x_pos = times[ef]
                if event_key == "entry":
                    y_pos = max(ax1.get_ylim()) * 0.95
                    xytext_offset = (0, 30)
                elif event_key == "snapshot_freeze":
                    y_pos = ax1.get_ylim()[1] * 0.88
                    xytext_offset = (30, 25)
                elif event_key == "anomaly":
                    y_pos = min(ax1.get_ylim()) * 1.05
                    xytext_offset = (0, -30)
                elif event_key == "take_profit":
                    y_pos = max(ax1.get_ylim()) * 0.82
                    xytext_offset = (0, 35)
                elif event_key == "stop_loss":
                    y_pos = max(ax1.get_ylim()) * 0.82
                    xytext_offset = (0, 35)
                else:
                    y_pos = max(ax1.get_ylim()) * 0.90
                    xytext_offset = (0, 25)

                ax1.annotate(
                    text, xy=(x_pos, y_pos), xytext=xytext_offset,
                    textcoords="offset points",
                    ha="center", va="center", fontsize=11, fontweight="bold",
                    color=color, alpha=alpha,
                    arrowprops=dict(arrowstyle="->", color=color, alpha=alpha,
                                    lw=1.5),
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                              edgecolor=color, alpha=alpha * 0.85),
                    zorder=99,
                )

        # --- A5: Title card ---
        if frame < intro_frames:
            fade_in = (frame + 1) / intro_frames
            title_card.set_text(f"{title_text}\n{params_text}")
            title_card.set_alpha(fade_in)
            title_card.set_fontsize(16)
            # Dim the axes during intro
            for ax in (ax1, ax2, ax3):
                ax.patch.set_alpha(0.3 + 0.7 * fade_in)
        else:
            title_card.set_alpha(0.0)
            for ax in (ax1, ax2, ax3):
                ax.patch.set_alpha(1.0)

        # --- A5: End card ---
        if outro_offset >= 0:
            fade_in = min((outro_offset + 1) / outro_frames, 1.0)
            end_card.set_text(
                f"{title_text} — Complete\n\n"
                f"Exit: {result.exit_action}\n"
                f"K-lines: {N}"
            )
            end_card.set_alpha(fade_in)
            end_card.set_fontsize(16)
        else:
            end_card.set_alpha(0.0)

        # --- Exit highlight & A4: Pulse ---
        if exit_idx is not None and actual_frame >= exit_idx:
            eix = exit_idx
            ep = prices[eix]
            er = residuals[eix]
            ec = confidences[eix]

            exit_scatter.set_data([times[eix]], [ep])
            exit_bar.set_data([times[eix]], [er])
            exit_conf_dot.set_data([times[eix]], [ec])

            # A4: 4-layer pulse starting from exit frame
            # Pulse plays for 8 frames after exit becomes visible
            pulse_offset = frame - eix

            if 0 <= pulse_offset < 8:  # 8 frames of total pulse
                pulse_specs = [
                    (0.003, 0.8,  RED,         3.0),
                    (0.006, 0.5,  RED,         2.0),
                    (0.012, 0.2,  RED,         1.0),
                    (0.020, 0.08, PULSE_ORANGE, 0.5),
                ]
                y_range = max(abs(ax1.get_ylim()[1] - ax1.get_ylim()[0]), 0.1)
                for idx, (radius_frac, alpha, color, lw) in enumerate(pulse_specs):
                    # Stagger: each layer appears 1 frame after the previous
                    layer_frame = pulse_offset - idx
                    if layer_frame < 0:
                        continue
                    layer_alpha = alpha * min(layer_frame / 2.0, 1.0)
                    if layer_alpha < 0.01:
                        continue
                    r = radius_frac * y_range
                    circle = plt.Circle(
                        (times[eix], ep), radius=r,
                        color=color, alpha=layer_alpha,
                        zorder=49, fill=False, linewidth=lw,
                    )
                    ax1.add_patch(circle)
                    pulse_patches.append(circle)

        # Clean up old pulse patches
        for pp in pulse_patches[:-4]:  # keep max 4 most recent
            try:
                pp.remove()
            except (ValueError, AttributeError):
                pass
        pulse_patches = pulse_patches[-4:]

        # Clean up old annotations (remove all patches/texts from ax1
        # that aren't our persistent artists)
        persistent_artists = {
            line_price, line_pred, exit_scatter,
            line_conf, exit_conf_dot, exit_bar,
        }
        for child in list(ax1.texts):
            # Keep only current-frame annotations; Annotation bbox patches
            # are children of the annotation, not separate
            pass

        return ([line_price, line_pred, exit_scatter, line_conf, exit_conf_dot,
                 exit_bar, progress_text] + list(bar_container))

    # ── Create animation ──────────────────────────────────────────
    ani = FuncAnimation(
        fig, _update, frames=total_frames,
        interval=1000 // fps, blit=False, repeat=False,
    )

    # ── Save ──────────────────────────────────────────────────────
    try:
        if fmt == "mp4":
            writer = FFMpegWriter(fps=fps, metadata={"title": result.name})
            ani.save(output, writer=writer, dpi=dpi)
        else:
            writer = PillowWriter(fps=fps)
            ani.save(output, writer=writer, dpi=dpi)
    except (FileNotFoundError, RuntimeError):
        fallback = str(Path(output).with_suffix(".gif"))
        writer = PillowWriter(fps=fps)
        ani.save(fallback, writer=writer, dpi=dpi)
        output = fallback

    plt.close(fig)
    return Path(output)


def create_all_animations(
    results: list[ScenarioResult],
    fps: int = 5,
    fmt: str = "mp4",
) -> list[Path]:
    """Batch generate animations for all scenarios."""
    paths = []
    for r in results:
        p = create_animation(r, fps=fps, fmt=fmt)
        paths.append(p)
    return paths
