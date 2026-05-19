"""
main.py – Orchestrates the full Assignment 4 pipeline.

Run with:
    python -X utf8 main.py

Steps
-----
1. Load & preprocess data
2. Feature selection analysis
3. Train and evaluate 5 classification models
4. Overfitting investigation (learning curves)
5. Model comparison (ROC curves, confusion matrices)
6. SHAP explainability on final model (Gradient Boosting)
7. Predictions on income_test.csv + gender fairness analysis
"""
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (saves figures to disk)

# ── Project modules ───────────────────────────────────────────────────────────
from config import DATA_TRAIN, DATA_TEST, TEMPLATE_FILE
from preprocessing     import load_data, build_features
from feature_selection import run_feature_selection
from models            import (train_and_evaluate, print_comparison_table,
                                plot_learning_curves, plot_roc_curves,
                                plot_confusion_matrices)
from explainability    import run_shap_analysis
from predict           import generate_predictions


def _section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    # ── 1. Load data ──────────────────────────────────────────────────────────
    _section("STEP 1 – LOAD DATA")
    df_train, df_test, template = load_data(DATA_TRAIN, DATA_TEST, TEMPLATE_FILE)

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    _section("STEP 2 – PREPROCESSING")
    (X_scaled, y,
     X_tr, X_val, y_tr, y_val,
     X_test_scaled,
     feature_names, encoders) = build_features(df_train, df_test)

    # ── 3. Feature selection ──────────────────────────────────────────────────
    _section("STEP 3 – FEATURE SELECTION")
    run_feature_selection(X_tr, y_tr, feature_names)

    # ── 4. Train & evaluate models ────────────────────────────────────────────
    _section("STEP 4 – MODEL TRAINING & EVALUATION")
    results = train_and_evaluate(X_tr, y_tr, X_val, y_val)

    # ── 5. Overfitting visualisation (learning curves) ────────────────────────
    _section("STEP 5 – OVERFITTING INVESTIGATION")
    plot_learning_curves(results, X_scaled, y)

    # ── 6. Comparison: ROC curves + confusion matrices ────────────────────────
    _section("STEP 6 – MODEL COMPARISON")
    print_comparison_table(results)
    plot_roc_curves(results, y_val)
    plot_confusion_matrices(results, y_val)

    # ── 7. Select best model (highest AUC = Gradient Boosting) ───────────────
    _section("STEP 7 – FINAL MODEL SELECTION")
    final_model = max(results, key=lambda r: r["auc"])["model"]
    print(f"Selected: {max(results, key=lambda r: r['auc'])['name']}")
    print("Retraining on full training set...")
    final_model.fit(X_scaled, y)

    # ── 8. SHAP explainability ────────────────────────────────────────────────
    _section("STEP 8 – SHAP EXPLAINABILITY (Task 2)")
    run_shap_analysis(final_model, X_val, feature_names)

    # ── 9. Predict on test set ────────────────────────────────────────────────
    _section("STEP 9 – PREDICTIONS ON NEW INSTANCES (Task 3)")
    generate_predictions(final_model, X_test_scaled, df_test, results, template)

    # ── Done ──────────────────────────────────────────────────────────────────
    _section("ALL DONE  –  figures saved to ./figures/")


if __name__ == "__main__":
    main()
