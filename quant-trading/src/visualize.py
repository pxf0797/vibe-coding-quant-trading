"""Visualize exit pipeline decisions — price trajectory, residual, confidence."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体：macOS 用 PingFang，fallback 到 sans-serif
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("charts")
BLUE = "#2563eb"
ORANGE = "#f97316"
GREEN = "#16a34a"
RED = "#dc2626"
GRAY = "#6b7280"


def _ensure_dir() -> None:
    OUT.mkdir(exist_ok=True)


def plot_scenario(
    filename: str,
    title: str,
    times: list[float],
    actuals: list[float],
    predicted: list[float] | None,
    snapshot_price: float,
    valley_price: float,
    residuals: list[float],
    confidences: list[float],
    exit_idx: int | None,
    exit_action: str,
    no_recalc_threshold: float,
    emergency_divergence: float,
) -> Path:
    """Generate a 3-panel plot: price trajectory, residual, confidence."""
    _ensure_dir()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # ── Panel 1: Price ──
    t = np.array(times)
    ax1.plot(t, actuals, color=BLUE, linewidth=1.5, label="Actual Price")
    if predicted:
        ax1.plot(t, predicted, color=ORANGE, linestyle="--", linewidth=1.5, label="Cubic Trajectory")
    ax1.axhline(snapshot_price, color=GRAY, linestyle=":", linewidth=1, label=f"Snapshot P₀={snapshot_price:.2f}")
    ax1.axhline(valley_price, color=GREEN, linestyle=":", linewidth=1, label=f"Valley Target={valley_price:.2f}")
    if exit_idx is not None:
        ax1.scatter(t[exit_idx], actuals[exit_idx], color=RED, s=100, zorder=5,
                    marker="X", label=f"Exit: {exit_action}")
    ax1.set_ylabel("Price")
    ax1.set_title(title, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Residual % ──
    ax2.fill_between(t, 0, residuals, alpha=0.15, color=ORANGE)
    ax2.plot(t, residuals, color=ORANGE, linewidth=1.5)
    ax2.axhline(0, color=GRAY, linestyle="-", linewidth=0.5)
    ax2.axhline(emergency_divergence * 100, color=RED, linestyle="--", linewidth=1,
                label=f"Emergency ±{emergency_divergence*100:.1f}%")
    ax2.axhline(-emergency_divergence * 100, color=RED, linestyle="--", linewidth=1)
    if exit_idx is not None:
        ax2.scatter(t[exit_idx], residuals[exit_idx], color=RED, s=80, zorder=5, marker="X")
    ax2.set_ylabel("Residual %")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: Confidence ──
    ax3.plot(t, confidences, color=GREEN, linewidth=1.5, label="Confidence")
    ax3.axhline(no_recalc_threshold, color=RED, linestyle="--", linewidth=1,
                label=f"Stop Threshold={no_recalc_threshold}")
    ax3.fill_between(t, 0, confidences, alpha=0.1, color=GREEN)
    ax3.fill_between(t, 0, no_recalc_threshold, alpha=0.08, color=RED)
    if exit_idx is not None:
        ax3.scatter(t[exit_idx], confidences[exit_idx], color=RED, s=80, zorder=5, marker="X")
    ax3.set_ylabel("Confidence")
    ax3.set_xlabel("K-line Index")
    ax3.set_ylim(0, 1.05)
    ax3.legend(loc="upper left", fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = OUT / filename
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_summary_dashboard(scenarios: list[dict]) -> Path:
    """4-scenario comparison in a 2x2 grid."""
    _ensure_dir()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, sc in zip(axes.flat, scenarios):
        t = np.array(sc["times"])
        ax.plot(t, sc["actuals"], color=BLUE, linewidth=1.2, label="Actual")
        if sc.get("predicted"):
            ax.plot(t, sc["predicted"], color=ORANGE, linestyle="--", linewidth=1.2, label="Predicted")
        ax.axhline(sc["snapshot_price"], color=GRAY, linestyle=":", linewidth=0.8)
        ax.axhline(sc["valley_price"], color=GREEN, linestyle=":", linewidth=0.8)
        if sc.get("exit_idx") is not None:
            ax.scatter(t[sc["exit_idx"]], sc["actuals"][sc["exit_idx"]],
                       color=RED, s=80, zorder=5, marker="X")
        ax.set_title(sc["name"], fontweight="bold", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Exit Pipeline — Scenario Comparison", fontweight="bold", fontsize=14)
    plt.tight_layout()
    filepath = OUT / "dashboard.png"
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath
