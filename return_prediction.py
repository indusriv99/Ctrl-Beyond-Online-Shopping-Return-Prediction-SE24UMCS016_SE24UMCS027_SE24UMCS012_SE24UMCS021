"""Online Shopping Return Prediction (EDS Project, CS5113).

Run:   python return_prediction.py --train train.csv --test cleaned_test.csv
Quick: add --sample 5000 to check the pipeline on a small subset first.
Needs: pandas numpy scipy scikit-learn matplotlib joblib
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, roc_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET, ID = "returned", "order_id"
NUM = ["customer_age", "product_price", "discount_percent", "product_rating",
       "past_purchase_count", "past_return_rate", "delivery_delay_days",
       "session_length_minutes", "num_product_views", "used_coupon"]
CAT = ["device_type", "product_category", "shipping_method", "payment_method"]

# Allowed (min, max). delivery_delay_days is not listed: negative can mean early delivery.
# product_rating is not listed: cleaned_test.csv has about 7% of ratings below 1, so confirm
# the true scale with your data source. To test a 1-5 scale, add "product_rating": (1, 5).
RANGES = {"product_price": (0, None), "discount_percent": (0, 100),
          "num_product_views": (0, None), "session_length_minutes": (0, None),
          "past_return_rate": (0, 1)}

# Feature groups removed one at a time in the ablation study
ABLATION = {"past_return_rate": ["past_return_rate"],
            "purchase_history": ["past_return_rate", "past_purchase_count"],
            "price_discount": ["product_price", "discount_percent", "used_coupon"],
            "delivery_shipping": ["delivery_delay_days", "shipping_method"],
            "browsing": ["session_length_minutes", "num_product_views", "device_type"],
            "product": ["product_category", "product_rating"]}


def load(path, need_target):
    with open(path, encoding="utf-8-sig") as fh:
        sep = "\t" if "\t" in fh.readline() else ","   # tab- or comma-separated
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()
    required = NUM + CAT + [ID] + ([TARGET] if need_target else [])
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    return df


def clean(df, name):
    """Same rules for train and test. Invalid values become NaN and are imputed
    inside the model pipeline (fitted on training folds only, so no leakage)."""
    df = df.copy()
    for col in NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        df[col] = df[col].round(6)   # train and test were saved with different precision
    for col, (lo, hi) in RANGES.items():
        bad = pd.Series(False, index=df.index)
        if lo is not None:
            bad |= df[col] < lo
        if hi is not None:
            bad |= df[col] > hi
        print(f"[{name}] {col}: {bad.sum()} out-of-range values")
        df.loc[bad, col] = np.nan
    for col in CAT:
        df[col] = df[col].astype("string").str.strip().str.lower().fillna("unknown").astype(object)
    return df


def make_pipeline(model, features):
    num = [c for c in NUM if c in features]
    cat = [c for c in CAT if c in features]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return Pipeline([("prep", prep), ("model", model)])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "accuracy": accuracy_score(y, pred),
            "balanced_acc": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "brier": brier_score_loss(y, p)}


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


def eda(df, out):
    df[NUM + [TARGET]].describe().T.to_csv(out / "eda_summary.csv")
    ax = df[TARGET].value_counts().sort_index().plot.bar()
    ax.set_title("Target distribution (0 = kept, 1 = returned)")
    save_plot(out / "eda_target.png")

    fig, axes = plt.subplots(5, 2, figsize=(12, 16))
    for ax, col in zip(axes.flat, NUM):
        bins = np.histogram_bin_edges(df[col].dropna(), bins=30)
        for label in (0, 1):
            ax.hist(df.loc[df[TARGET] == label, col].dropna(), bins=bins, density=True,
                    alpha=0.5, label=f"returned={label}")
        ax.set_title(col)
        ax.legend()
    save_plot(out / "eda_numeric.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, col in zip(axes.flat, CAT):
        df.groupby(col)[TARGET].mean().sort_values().plot.barh(ax=ax)
        ax.set_title(f"Return rate by {col}")
    save_plot(out / "eda_categorical.png")

    corr = df[NUM + [TARGET]].corr()
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=90)
    plt.yticks(range(len(corr)), corr.columns)
    plt.colorbar()
    plt.title("Correlation matrix")
    save_plot(out / "eda_correlation.png")


def drift_check(train, test, out):
    """Large differences can mean train and test were cleaned differently."""
    rows = []
    for col in NUM:
        a, b = train[col].dropna(), test[col].dropna()
        rows.append({"feature": col, "train_min": a.min(), "test_min": b.min(),
                     "train_max": a.max(), "test_max": b.max(),
                     "train_mean": a.mean(), "test_mean": b.mean(),
                     "ks_statistic": ks_2samp(a, b).statistic})
    table = pd.DataFrame(rows).sort_values("ks_statistic", ascending=False)
    table.to_csv(out / "train_test_drift.csv", index=False)
    print("\nTrain vs test (KS statistic, closer to 0 is better)\n",
          table[["feature", "ks_statistic"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--sample", type=int, help="use only N training rows (debugging)")
    ap.add_argument("--n-iter", type=int, default=15, help="tuning trials")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load and clean
    train, test = load(args.train, True), load(args.test, False)
    if train[TARGET].isna().any() or not set(train[TARGET].unique()) <= {0, 1}:
        raise SystemExit(f"'{TARGET}' must be 0/1. Found: {train[TARGET].unique()[:10]}")
    n = len(train)
    train = train.drop_duplicates(subset=[c for c in train.columns if c != ID])
    print(f"Removed {n - len(train)} duplicate training rows")
    if args.sample and args.sample < len(train):
        train, _ = train_test_split(train, train_size=args.sample, stratify=train[TARGET],
                                    random_state=SEED)
    train, test = clean(train, "train"), clean(test, "test")

    # 2. Hold out 20% and do not use it until the final evaluation
    features = NUM + CAT          # order_id is deliberately excluded
    X_dev, X_hold, y_dev, y_hold = train_test_split(
        train[features], train[TARGET].astype(int), test_size=0.2,
        stratify=train[TARGET], random_state=SEED)
    print(f"Development: {len(X_dev)}, hold-out: {len(X_hold)}, return rate: {y_dev.mean():.3f}")

    # 3. EDA on development data only
    dev = X_dev.assign(**{TARGET: y_dev})
    eda(dev, out)
    drift_check(dev, test, out)

    # 4. Baseline and models, compared with 5-fold cross-validation
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "baseline_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                n_jobs=-1, random_state=SEED),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, random_state=SEED)}
    rows = []
    for name, model in models.items():
        s = cross_validate(make_pipeline(model, features), X_dev, y_dev, cv=cv,
                           scoring=["roc_auc", "average_precision"], return_train_score=True)
        rows.append({"model": name,
                     "train_auc": s["train_roc_auc"].mean(),
                     "cv_auc": s["test_roc_auc"].mean(),
                     "cv_auc_std": s["test_roc_auc"].std(),
                     "cv_pr_auc": s["test_average_precision"].mean()})
        print(f"finished {name}")
    comparison = pd.DataFrame(rows).sort_values("cv_auc", ascending=False)
    comparison.to_csv(out / "model_comparison.csv", index=False)
    print("\n", comparison.round(4).to_string(index=False))
    best_name = comparison[comparison.model != "baseline_majority"].iloc[0]["model"]

    # 5. Tune the best model
    grids = {
        "logistic_regression": {"model__C": np.logspace(-3, 2, 30),
                                "model__class_weight": [None, "balanced"]},
        "random_forest": {"model__n_estimators": [200, 300],
                          "model__max_depth": [6, 10, 16, None],
                          "model__min_samples_leaf": [10, 20, 50, 100],
                          "model__max_features": ["sqrt", 0.5]},
        "gradient_boosting": {"model__learning_rate": [0.02, 0.05, 0.1],
                              "model__max_iter": [150, 300, 500],
                              "model__max_leaf_nodes": [15, 31, 63],
                              "model__min_samples_leaf": [20, 50, 100],
                              "model__l2_regularization": [0, 0.1, 1.0]}}
    search = RandomizedSearchCV(make_pipeline(models[best_name], features), grids[best_name],
                                n_iter=args.n_iter, scoring="roc_auc", cv=cv,
                                random_state=SEED)
    search.fit(X_dev, y_dev)
    best = search.best_estimator_
    pd.DataFrame(search.cv_results_).to_csv(out / "tuning_log.csv", index=False)
    print(f"\nBest: {best_name}, tuned CV AUC {search.best_score_:.4f}\n{search.best_params_}")

    # 6. Choose the decision threshold (max balanced accuracy) from out-of-fold predictions.
    #    Max F1 is not used: with similar class sizes it flags almost every order as returned.
    oof = cross_val_predict(clone(best), X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(y_dev, oof)
    threshold = float(thr[(tpr - fpr).argmax()])
    print(f"Chosen threshold: {threshold:.3f}")

    # 7. Ablation study (development data only)
    base_auc = cross_validate(clone(best), X_dev, y_dev, cv=cv,
                              scoring="roc_auc")["test_score"].mean()
    ablation = [{"removed": "nothing", "cv_auc": base_auc, "change": 0.0}]
    for group, cols in ABLATION.items():
        keep = [c for c in features if c not in cols]
        auc = cross_validate(make_pipeline(clone(best.named_steps["model"]), keep),
                             X_dev[keep], y_dev, cv=cv, scoring="roc_auc")["test_score"].mean()
        ablation.append({"removed": group, "cv_auc": auc, "change": auc - base_auc})
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(out / "ablation.csv", index=False)
    print("\nAblation\n", ablation.round(4).to_string(index=False))

    # 8. Final evaluation, once, on the hold-out set
    p = best.predict_proba(X_hold)[:, 1]
    dummy = DummyClassifier(strategy="most_frequent").fit(X_dev, y_dev)
    final = pd.DataFrame({
        "baseline": metrics(y_hold, dummy.predict_proba(X_hold)[:, 1], 0.5),
        "model_at_0.5": metrics(y_hold, p, 0.5),
        "model_at_chosen_threshold": metrics(y_hold, p, threshold)}).T
    final.to_csv(out / "holdout_metrics.csv")
    print("\nHold-out results\n", final.round(4).to_string())

    pred = (p >= threshold).astype(int)
    RocCurveDisplay.from_predictions(y_hold, p)
    save_plot(out / "roc_curve.png")
    PrecisionRecallDisplay.from_predictions(y_hold, p)
    save_plot(out / "pr_curve.png")
    ConfusionMatrixDisplay.from_predictions(y_hold, pred)
    save_plot(out / "confusion_matrix.png")

    # 9. Error analysis by segment
    errors = X_hold.assign(actual=y_hold, predicted=pred, probability=p)
    seg_rows = []
    for col in CAT:
        for value, g in errors.groupby(col):
            seg_rows.append({"feature": col, "value": value, "n": len(g),
                             "return_rate": g.actual.mean(),
                             "precision": precision_score(g.actual, g.predicted, zero_division=0),
                             "recall": recall_score(g.actual, g.predicted, zero_division=0),
                             "error_rate": (g.actual != g.predicted).mean()})
    pd.DataFrame(seg_rows).to_csv(out / "error_by_segment.csv", index=False)
    wrong = errors[errors.actual != errors.predicted]
    wrong = wrong.assign(confidence_gap=(wrong.probability - wrong.actual).abs())
    wrong.nlargest(50, "confidence_gap").to_csv(out / "worst_errors.csv", index=False)

    # 10. Feature importance (association only, not causation)
    imp = permutation_importance(best, X_hold, y_hold, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=features).sort_values()
    imp.to_csv(out / "feature_importance.csv", header=["auc_drop"])
    imp.plot.barh(figsize=(8, 6), title="Permutation importance (drop in ROC-AUC)")
    save_plot(out / "feature_importance.png")

    # 11. Refit on all labelled data and predict the unlabelled test set
    best.fit(train[features], train[TARGET].astype(int))
    test_p = best.predict_proba(test[features])[:, 1]
    pd.DataFrame({ID: test[ID], "return_probability": test_p,
                  TARGET: (test_p >= threshold).astype(int)}
                 ).to_csv(out / "test_predictions.csv", index=False)
    joblib.dump({"model": best, "threshold": threshold, "features": features},
                out / "return_model.joblib")
    print(f"\nDone. All outputs are in {out.resolve()}")


if __name__ == "__main__":
    main()
