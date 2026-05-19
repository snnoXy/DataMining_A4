"""
models.py – Model training, evaluation, overfitting analysis, and comparison plots.

Covers:
  - Logistic Regression
  - Decision Tree (unpruned) – overfitting demo
  - Decision Tree (pruned)   – regularisation fix
  - Random Forest            – ensemble
  - Gradient Boosting        – ensemble
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     learning_curve)
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              precision_score, recall_score,
                              f1_score, confusion_matrix,
                              RocCurveDisplay, ConfusionMatrixDisplay)

from config import FIGURES_DIR, RANDOM_STATE, CV_FOLDS


# ── Cross-validation strategy (shared) ────────────────────────────────────────
CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def _evaluate_single(name, model, X_tr, y_tr, X_val, y_val):
    """Fit model, compute metrics, print results, return result dict."""
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    acc  = accuracy_score(y_val, y_pred)
    auc  = roc_auc_score(y_val, y_prob)
    p1   = precision_score(y_val, y_pred, pos_label=1)
    r1   = recall_score(y_val, y_pred, pos_label=1)
    p0   = precision_score(y_val, y_pred, pos_label=0)
    r0   = recall_score(y_val, y_pred, pos_label=0)
    f1   = f1_score(y_val, y_pred)
    cv_acc = cross_val_score(model, X_tr, y_tr, cv=CV,
                              scoring="accuracy").mean()

    print(f"\n{'-'*55}")
    print(f"  {name}")
    print(f"{'-'*55}")
    print(f"  Accuracy : {acc:.4f}   (CV mean: {cv_acc:.4f})")
    print(f"  AUC      : {auc:.4f}")
    print(f"  Precision – high: {p1:.4f}  low: {p0:.4f}")
    print(f"  Recall    – high: {r1:.4f}  low: {r0:.4f}")
    print(f"  F1 (high): {f1:.4f}")

    return dict(name=name, model=model, acc=acc, auc=auc,
                p1=p1, r1=r1, p0=p0, r0=r0, f1=f1,
                y_pred=y_pred, y_prob=y_prob)


def train_and_evaluate(X_tr, y_tr, X_val, y_val):
    """
    Train all five models, evaluate on validation set.

    Returns
    -------
    results : list of result dicts (one per model)
    """
    results = []

    # ── Logistic Regression ───────────────────────────────────────────────────
    results.append(_evaluate_single(
        "Logistic Regression",
        LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE),
        X_tr, y_tr, X_val, y_val,
    ))

    # ── Decision Tree (unpruned) – overfitting demonstration ─────────────────
    dt_overfit = DecisionTreeClassifier(random_state=RANDOM_STATE)
    results.append(_evaluate_single(
        "Decision Tree (unpruned)", dt_overfit, X_tr, y_tr, X_val, y_val,
    ))
    dt_train_acc = accuracy_score(y_tr, dt_overfit.predict(X_tr))
    print(f"\n  !! Overfitting – Train acc: {dt_train_acc:.4f}  "
          f"Val acc: {results[-1]['acc']:.4f}  "
          f"Gap: {dt_train_acc - results[-1]['acc']:.4f}")

    # ── Decision Tree (pruned) – regularisation ───────────────────────────────
    dt_pruned = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                       random_state=RANDOM_STATE)
    results.append(_evaluate_single(
        "Decision Tree (pruned, depth=6)", dt_pruned, X_tr, y_tr, X_val, y_val,
    ))
    dt_p_train = accuracy_score(y_tr, dt_pruned.predict(X_tr))
    print(f"\n  Pruned – Train acc: {dt_p_train:.4f}  "
          f"Val acc: {results[-1]['acc']:.4f}  "
          f"Gap: {dt_p_train - results[-1]['acc']:.4f}")

    # ── Random Forest ─────────────────────────────────────────────────────────
    results.append(_evaluate_single(
        "Random Forest (ensemble)",
        RandomForestClassifier(n_estimators=200, max_depth=12,
                               min_samples_leaf=5,
                               random_state=RANDOM_STATE),
        X_tr, y_tr, X_val, y_val,
    ))

    # ── Gradient Boosting ─────────────────────────────────────────────────────
    results.append(_evaluate_single(
        "Gradient Boosting (ensemble)",
        GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                   max_depth=4, subsample=0.8,
                                   random_state=RANDOM_STATE),
        X_tr, y_tr, X_val, y_val,
    ))

    return results


def print_comparison_table(results):
    """Print a formatted comparison table of all model metrics."""
    comp = pd.DataFrame([{
        "Model":       r["name"],
        "Accuracy":    f"{r['acc']:.4f}",
        "AUC":         f"{r['auc']:.4f}",
        "Prec(high)":  f"{r['p1']:.4f}",
        "Rec(high)":   f"{r['r1']:.4f}",
        "Prec(low)":   f"{r['p0']:.4f}",
        "Rec(low)":    f"{r['r0']:.4f}",
    } for r in results])
    print(comp.to_string(index=False))


def plot_learning_curves(results, X_scaled, y):
    """
    Plot learning curves for unpruned vs pruned Decision Tree
    to visualise overfitting and the effect of regularisation.
    """
    FIGURES_DIR.mkdir(exist_ok=True)

    dt_overfit = next(r["model"] for r in results
                      if r["name"] == "Decision Tree (unpruned)")
    dt_pruned  = next(r["model"] for r in results
                      if "pruned" in r["name"] and "unpruned" not in r["name"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (name, mdl, col) in zip(axes, [
        ("Decision Tree (unpruned)", dt_overfit, "#e05c5c"),
        ("Decision Tree (pruned)",   dt_pruned,  "#4f86c6"),
    ]):
        sizes, tr_sc, val_sc = learning_curve(
            mdl, X_scaled, y, cv=CV,
            train_sizes=np.linspace(0.1, 1.0, 10), scoring="accuracy")
        ax.plot(sizes, tr_sc.mean(1),  "o-",  color=col,   label="Train")
        ax.plot(sizes, val_sc.mean(1), "s--", color="gray", label="Validation")
        ax.fill_between(sizes, tr_sc.min(1),  tr_sc.max(1),  alpha=0.1, color=col)
        ax.fill_between(sizes, val_sc.min(1), val_sc.max(1), alpha=0.1, color="gray")
        ax.set_title(f"Learning Curve – {name}")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURES_DIR / "learning_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved {path.name}")


def plot_roc_curves(results, y_val):
    """Plot ROC curves for all models on the validation set."""
    FIGURES_DIR.mkdir(exist_ok=True)
    colors = ["#e05c5c", "#f0a500", "#4f86c6", "#48bb78", "#9f7aea"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for r, c in zip(results, colors):
        RocCurveDisplay.from_predictions(
            y_val, r["y_prob"],
            name=f"{r['name']} (AUC={r['auc']:.3f})",
            ax=ax, color=c,
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC Curves – All Models")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "roc_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  -> Saved {path.name}")


def plot_confusion_matrices(results, y_val):
    """Plot confusion matrices for all models side by side."""
    FIGURES_DIR.mkdir(exist_ok=True)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    for ax, r in zip(axes, results):
        ConfusionMatrixDisplay(
            confusion_matrix(y_val, r["y_pred"]),
            display_labels=["low", "high"],
        ).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(r["name"], fontsize=8)

    plt.suptitle("Confusion Matrices", y=1.02)
    plt.tight_layout()

    path = FIGURES_DIR / "confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved {path.name}")
