"""
predict.py – Task 3: predict income on income_test.csv and analyse gender fairness.

Outputs:
  - Filled predictions_template.csv
  - Predicted probability distribution plot
  - Gender fairness histogram
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import FIGURES_DIR, TEMPLATE_FILE


def generate_predictions(model, X_test_scaled, df_test, results, template):
    """
    Apply the final model to the test set, report summary statistics,
    perform a gender fairness analysis, and save predictions.

    Parameters
    ----------
    model         : fitted final model
    X_test_scaled : scaled test feature matrix
    df_test       : raw test DataFrame (for 'sex' column)
    results       : list of result dicts from models.train_and_evaluate
    template      : predictions_template DataFrame
    """
    FIGURES_DIR.mkdir(exist_ok=True)

    test_pred = model.predict(X_test_scaled)
    test_prob = model.predict_proba(X_test_scaled)[:, 1]

    n_high = int((test_pred == 1).sum())
    n_low  = int((test_pred == 0).sum())
    total  = len(test_pred)

    print(f"Test predictions – high: {n_high} ({n_high/total:.1%})  "
          f"low: {n_low} ({n_low/total:.1%})")

    # ── Estimated accuracy (from validation set) ───────────────────────────────
    gb_res = next(r for r in results if "Gradient Boosting" in r["name"])
    print(f"\nEstimated accuracy (val set proxy) : {gb_res['acc']:.4f}")
    print(f"Estimated AUC     (val set proxy) : {gb_res['auc']:.4f}")

    # ── Gender fairness ────────────────────────────────────────────────────────
    _gender_fairness(df_test, test_pred, test_prob)

    # ── Plots ──────────────────────────────────────────────────────────────────
    _plot_probability_distribution(test_pred, test_prob)
    _plot_fairness_by_gender(df_test, test_prob)

    # ── Save predictions ───────────────────────────────────────────────────────
    template["income"] = ["high" if p == 1 else "low" for p in test_pred]
    template.to_csv(TEMPLATE_FILE, index=False)
    print(f"\n  -> Predictions saved to {TEMPLATE_FILE}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _gender_fairness(df_test, test_pred, test_prob):
    """Print demographic parity rates by gender."""
    print("\n-- Gender Fairness Analysis --")
    df = df_test.copy()
    df["pred"]      = test_pred
    df["pred_prob"] = test_prob

    for gender in ["Male", "Female"]:
        mask = df["sex"] == gender
        rate = (df.loc[mask, "pred"] == 1).mean()
        print(f"  {gender:6s}: n={mask.sum():4d}   predicted high: {rate:.1%}")

    male_rate   = (df.loc[df["sex"] == "Male",   "pred"] == 1).mean()
    female_rate = (df.loc[df["sex"] == "Female", "pred"] == 1).mean()
    print(f"\n  Disparity ratio (male/female): {male_rate/female_rate:.2f}x")
    print("  Note: A ratio close to 1.0 indicates demographic parity.")


def _plot_probability_distribution(test_pred, test_prob):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(test_prob[test_pred == 1], bins=30, alpha=0.7,
            color="#48bb78", label="Predicted high")
    ax.hist(test_prob[test_pred == 0], bins=30, alpha=0.7,
            color="#e05c5c", label="Predicted low")
    ax.set_xlabel("Predicted probability  P(high income)")
    ax.set_ylabel("Count")
    ax.set_title("Predicted Probability Distribution – Test Set")
    ax.legend()
    plt.tight_layout()
    path = FIGURES_DIR / "test_pred_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved {path.name}")


def _plot_fairness_by_gender(df_test, test_prob):
    fig, ax = plt.subplots(figsize=(7, 4))
    for gender, col in [("Male", "#4f86c6"), ("Female", "#e07b39")]:
        mask = (df_test["sex"] == gender).values
        ax.hist(test_prob[mask], bins=25, alpha=0.6, color=col, label=gender)
    ax.set_xlabel("P(high income)")
    ax.set_ylabel("Count")
    ax.set_title("Predicted Probability by Gender – Test Set")
    ax.legend()
    plt.tight_layout()
    path = FIGURES_DIR / "fairness_by_gender.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved {path.name}")
