"""
explainability.py – SHAP-based model explainability (Task 2).

Produces:
  - Global feature importance bar chart
  - SHAP summary (beeswarm) plot
  - Per-instance waterfall-style charts for one high and one low prediction
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from config import FIGURES_DIR


def run_shap_analysis(model, X_val, feature_names):
    """
    Compute SHAP values and generate all explainability figures.

    Parameters
    ----------
    model        : fitted sklearn model (tree-based)
    X_val        : validation feature matrix (numpy array)
    feature_names: list of column names

    Returns
    -------
    shap_values : numpy array of shape (n_samples, n_features)
    explainer   : fitted shap.TreeExplainer
    """
    FIGURES_DIR.mkdir(exist_ok=True)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)

    _plot_global_importance(shap_values, feature_names)
    _plot_summary(shap_values, X_val, feature_names)
    _plot_individual_explanations(model, explainer, shap_values, X_val, feature_names)

    return shap_values, explainer


# ── Internal helpers ──────────────────────────────────────────────────────────

def _plot_global_importance(shap_values, feature_names):
    """Bar chart of mean |SHAP| per feature."""
    mean_shap = np.abs(shap_values).mean(axis=0)
    df = (pd.DataFrame({"feature": feature_names, "mean_|SHAP|": mean_shap})
            .sort_values("mean_|SHAP|", ascending=False)
            .reset_index(drop=True))

    print("\nGlobal feature importance (mean |SHAP|):")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(df["feature"][::-1], df["mean_|SHAP|"][::-1], color="#9f7aea")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global Feature Importance (SHAP) – Gradient Boosting")
    plt.tight_layout()
    path = FIGURES_DIR / "shap_global.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved {path.name}")


def _plot_summary(shap_values, X_val, feature_names):
    """SHAP beeswarm summary plot."""
    fig = plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_values, X_val, feature_names=feature_names,
                      show=False, plot_size=None)
    plt.title("SHAP Summary Plot – Gradient Boosting")
    plt.tight_layout()
    path = FIGURES_DIR / "shap_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved {path.name}")


def _plot_individual_explanations(model, explainer, shap_values, X_val, feature_names):
    """Waterfall-style bar charts for one high and one low prediction."""
    # Resolve base value (scalar) regardless of SHAP version
    ev = explainer.expected_value
    if hasattr(ev, "__len__") and len(ev) > 1:
        base = float(ev[1])
    elif hasattr(ev, "__len__"):
        base = float(ev[0])
    else:
        base = float(ev)

    preds    = model.predict(X_val)
    high_idx = int(np.where(preds == 1)[0][0])
    low_idx  = int(np.where(preds == 0)[0][0])

    for label, idx in [("high_earner", high_idx), ("low_earner", low_idx)]:
        sv      = shap_values[idx]
        pred_p  = model.predict_proba(X_val[[idx]])[0, 1]

        print(f"\n  [{label}]  base={base:.3f}  "
              f"sum(SHAP)={sv.sum():.3f}  pred_prob={pred_p:.3f}")

        contrib = (pd.DataFrame({"feature": feature_names, "shap": sv})
                     .assign(abs_shap=lambda d: d["shap"].abs())
                     .sort_values("abs_shap", ascending=False)
                     .drop(columns="abs_shap"))
        print(contrib.head(5).to_string(index=False))

        # Plot
        colors_bar = ["#e05c5c" if s > 0 else "#4f86c6" for s in contrib["shap"]]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(contrib["feature"][::-1], contrib["shap"][::-1],
                color=colors_bar[::-1])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("SHAP value  (contribution to P(high income))")
        ax.set_title(f"SHAP Explanation – {label.replace('_', ' ').title()} "
                     f"(instance #{idx})")
        plt.tight_layout()
        path = FIGURES_DIR / f"shap_{label}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  -> Saved {path.name}")
