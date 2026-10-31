"""Plotting styles and figures for ablation studies and experiment results.

Owner: Quang Anh (QA-3.2)
Rules: < 200 lines per file, < 50 lines per function.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
import pandas as pd

MODEL_PALETTE: Dict[str, str] = {
    "logreg": "#2563eb",
    "linear_svm": "#3b82f6",
    "svc_rbf": "#60a5fa",
    "decision_tree": "#15803d",
    "random_forest": "#16a34a",
    "knn": "#ea580c",
    "gaussian_nb": "#7c3aed",
    "mlp": "#dc2626",
    "tabnet": "#db2777",
    "dummy": "#4b5563",
}


def apply_style() -> Dict[str, str]:
    """Set global matplotlib style for report figures and return color palette."""
    plt.rcParams.update({
        "figure.figsize": (7.0, 4.5),
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.edgecolor": "#d1d5db",
        "axes.linewidth": 0.8,
    })
    return MODEL_PALETTE


def plot_ablation(
    df: Union[pd.DataFrame, str, Path],
    batch: Optional[str] = None,
    metric: str = "f1_macro",
    group_col: str = "model",
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot bar chart with error bars (mean +- std) from ablation experiment results."""
    data = pd.read_csv(df) if isinstance(df, (str, Path)) else df.copy()
    if batch and "batch" in data.columns:
        data = data[data["batch"] == batch]

    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"
    required = {mean_col, std_col, group_col}
    if required - set(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")
    if data.empty:
        raise ValueError("No results to plot for the requested batch")

    fig, target_ax = (plt.subplots() if ax is None else (ax.figure, ax))
    labels = data[group_col].astype(str).tolist()
    if data[group_col].duplicated().any() and "config_hash" in data:
        labels = [f"{label}\n{config}" for label, config in zip(labels, data["config_hash"])]
    means = data[mean_col].to_numpy()
    stds = data[std_col].to_numpy()
    colors = [MODEL_PALETTE.get(m, "#4b5563") for m in data.get("model", labels)]

    bars = target_ax.bar(
        range(len(labels)),
        means,
        yerr=stds,
        capsize=4,
        color=colors,
        edgecolor="#1f2937",
        linewidth=0.6,
        alpha=0.85,
    )
    target_ax.set_xticks(range(len(labels)))
    target_ax.set_xticklabels(labels, rotation=30, ha="right")
    target_ax.set_ylabel(f"{metric.replace('_', ' ').title()} (Mean ± Std)")
    batch_title = f" [{batch}]" if batch else ""
    target_ax.set_title(f"Ablation Analysis: {metric.replace('_', ' ').title()}{batch_title}")
    target_ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    return fig, target_ax


def save_fig(
    fig: plt.Figure,
    name: str,
    output_dir: Union[str, Path] = "reports/figures",
) -> Path:
    """Save matplotlib figure to reports/figures/<name>.png at 300 DPI."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".png") else f"{name}.png"
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return out_path
