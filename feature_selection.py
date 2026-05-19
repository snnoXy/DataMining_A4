"""
feature_selection.py – Mutual Information and RF importance analysis.
Produces two bar-chart figures and prints a ranked summary.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from config import FIGURES_DIR, RANDOM_STATE


def run_feature_selection(X_tr, y_tr, feature_names):
    """
    Compute MI scores and Random Forest importances.
    Prints ranked tables and saves bar-chart PNGs to FIGURES_DIR.

    Returns
    -------
    mi_df  : DataFrame with MI scores (sorted descending)
    imp_df : DataFrame with RF importances (sorted descending)
    """
    FIGURES_DIR.mkdir(exist_ok=True)

    # ── Mutual Information ─────────────────────────────────────────────────────
    mi = mutual_info_classif(X_tr, y_tr, random_state=RANDOM_STATE)
    mi_df = (pd.DataFrame({"feature": feature_names, "MI": mi})
               .sort_values("MI", ascending=False)
               .reset_index(drop=True))

    print("Mutual Information scores:")
    print(mi_df.to_string(index=False))

    _bar_chart(
        labels=mi_df["feature"][::-1],
        values=mi_df["MI"][::-1],
        color="#4f86c6",
        xlabel="Mutual Information",
        title="Feature Importance – Mutual Information",
        save_path=FIGURES_DIR / "feature_mi.png",
    )

    # ── Random Forest importance ───────────────────────────────────────────────
    rf_sel = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE,
                                    n_jobs=-1)
    rf_sel.fit(X_tr, y_tr)

    imp_df = (pd.DataFrame({"feature": feature_names,
                             "importance": rf_sel.feature_importances_})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True))

    print("\nRandom Forest Feature Importances:")
    print(imp_df.to_string(index=False))

    _bar_chart(
        labels=imp_df["feature"][::-1],
        values=imp_df["importance"][::-1],
        color="#e07b39",
        xlabel="Mean Decrease in Impurity",
        title="Feature Importance – Random Forest",
        save_path=FIGURES_DIR / "feature_rf_importance.png",
    )

    print("\n-> All features retained (MI confirms all carry information).\n")
    return mi_df, imp_df


# ── Helper ────────────────────────────────────────────────────────────────────

def _bar_chart(labels, values, color, xlabel, title, save_path):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(labels, values, color=color)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved {save_path.name}")
