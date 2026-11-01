"""Smoke tests for modules/plotting.py.

Owner: Quang Anh (QA-3.2)
Rules: < 200 lines per file, < 50 lines per function.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from modules.plotting import apply_style, plot_ablation, save_fig


def test_apply_style() -> None:
    """Verify that apply_style returns model color palette."""
    palette = apply_style()
    assert "logreg" in palette
    assert "random_forest" in palette
    assert "knn" in palette


def test_plot_ablation_and_save(tmp_path: Path) -> None:
    """Verify plot_ablation bar generation and save_fig output."""
    apply_style()
    df = pd.DataFrame({
        "batch": ["E0", "E0"],
        "model": ["dummy", "logreg"],
        "f1_macro_mean": [0.47, 0.62],
        "f1_macro_std": [0.01, 0.03],
    })
    fig, ax = plot_ablation(df, batch="E0", metric="f1_macro")
    assert fig is not None
    assert ax is not None
    assert [bar.get_height() for bar in ax.patches] == [0.47, 0.62]
    # Inspect the error bars themselves, not just whether a figure was created.
    segments = ax.containers[0].lines[2][0].get_segments()
    assert segments[0][:, 1].tolist() == pytest.approx([0.46, 0.48])

    saved = save_fig(fig, "test_plot", output_dir=tmp_path / "figures")
    assert saved.exists()
    assert saved.name == "test_plot.png"
    plt.close(fig)


def test_ablation_csv_filter_and_distinct_config_labels(tmp_path):
    data = pd.DataFrame({
        "batch": ["E2", "E2", "E8"], "model": ["logreg"] * 3,
        "config_hash": ["first", "second", "other"],
        "f1_macro_mean": [0.6, 0.7, 0.8], "f1_macro_std": [0.01] * 3,
    })
    path = tmp_path / "E2.csv"
    data.to_csv(path, index=False)
    fig, ax = plot_ablation(path, "E2", "f1_macro")
    assert len(ax.patches) == 2
    assert [label.get_text() for label in ax.get_xticklabels()] == ["logreg\nfirst", "logreg\nsecond"]
    plt.close(fig)
