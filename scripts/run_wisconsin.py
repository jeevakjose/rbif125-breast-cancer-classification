"""Exported analysis. Run from the repository root; see README.md."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

SEED = 42
WDBC_DIR = Path(os.environ.get("WDBC_DIR", "outputs/wisconsin"))

for folder in ["data", "results", "figures", "models"]:
    (WDBC_DIR / folder).mkdir(parents=True, exist_ok=True)

dataset = load_breast_cancer(as_frame=True)

X = dataset.data.copy()

# Original sklearn labels: 0 = malignant, 1 = benign.
# Recode so malignant is the positive class.
y = (dataset.target == 0).astype(int)
y.name = "malignant"

data = X.copy()
data["malignant"] = y

print("Dataset shape:", data.shape)
print("Number of features:", X.shape[1])

print("\nClass counts:")
print(
    y.value_counts()
    .sort_index()
    .rename(index={0: "Benign", 1: "Malignant"})
)

print("\nMissing values:", int(data.isna().sum().sum()))
print("\nFeature names:")
print(X.columns.tolist())

data.to_csv(
    WDBC_DIR / "data" / "wisconsin_diagnostic.csv",
    index=False,
)

from sklearn.model_selection import train_test_split

# Size: three measurements, each with mean, error, and worst summaries.
size_features = [
    column for column in X.columns
    if any(
        column == f"mean {measurement}"
        or column == f"{measurement} error"
        or column == f"worst {measurement}"
        for measurement in ["radius", "perimeter", "area"]
    )
]

# Expanded group: all 30 available measurements.
expanded_features = X.columns.tolist()

feature_groups = {
    "Size only": size_features,
    "Size + shape + texture": expanded_features,
}

assert len(size_features) == 9
assert len(expanded_features) == 30

# Check for identical feature profiles before splitting.
duplicate_profiles = X.duplicated(keep=False)
print("Rows with duplicated feature profiles:", duplicate_profiles.sum())

if duplicate_profiles.any():
    raise ValueError("Inspect duplicate profiles before creating splits.")

train_idx, test_idx = train_test_split(
    np.arange(len(X)),
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()
y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

assert set(train_idx).isdisjoint(test_idx)
assert len(train_idx) + len(test_idx) == len(X)

np.savez(
    WDBC_DIR / "data" / "split_indices.npz",
    train_idx=train_idx,
    test_idx=test_idx,
)

split_summary = pd.DataFrame([
    {
        "Split": name,
        "Total": len(labels),
        "Benign": int((labels == 0).sum()),
        "Malignant": int((labels == 1).sum()),
    }
    for name, labels in [
        ("Training", y_train),
        ("Test", y_test),
    ]
])

print("\nSize-only features:")
print(size_features)

print("\nFeature group sizes:")
for name, columns in feature_groups.items():
    print(f"{name}: {len(columns)}")

print("\nSplit summary:")
print(split_summary.to_string(index=False))
print("\nSplit indices saved.")

import time
import joblib

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Create identical folds for every model and feature group.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED,
)
cv_splits = list(cv.split(X_train, y_train))

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}

model_specs = {
    "Logistic regression": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=5000,
                random_state=SEED,
            )),
        ]),
        {"classifier__C": [0.1, 1.0, 10.0]},
    ),
    "Random forest": (
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=1,
        ),
        {
            "max_depth": [None, 5],
            "min_samples_leaf": [1, 3],
        },
    ),
}

wdbc_searches = {}
cv_records = []

for feature_group, columns in feature_groups.items():
    for model_name, (estimator, parameter_grid) in model_specs.items():

        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameter_grid,
            scoring=scoring,
            refit="f1",
            cv=cv_splits,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False,
        )

        start = time.perf_counter()
        search.fit(X_train[columns], y_train)
        elapsed = time.perf_counter() - start

        best_index = search.best_index_
        key = (model_name, feature_group)
        wdbc_searches[key] = search

        record = {
            "model": model_name,
            "feature_group": feature_group,
            "n_features": len(columns),
            "best_parameters": str(search.best_params_),
            "search_seconds": elapsed,
        }

        for metric in scoring:
            record[f"cv_{metric}"] = search.cv_results_[
                f"mean_test_{metric}"
            ][best_index]

        record["cv_f1_fold_sd"] = search.cv_results_[
            "std_test_f1"
        ][best_index]

        cv_records.append(record)

        filename = (
            model_name.lower().replace(" ", "_")
            + "_"
            + ("size" if feature_group == "Size only" else "expanded")
        )

        pd.DataFrame(search.cv_results_).to_csv(
            WDBC_DIR / "results" / f"{filename}_cv_search.csv",
            index=False,
        )

        joblib.dump(
            {
                "model": search.best_estimator_,
                "feature_columns": columns,
                "seed": SEED,
                "positive_class": "Malignant",
            },
            WDBC_DIR / "models" / f"{filename}.joblib",
        )

        print(f"Finished: {model_name} | {feature_group}")

wdbc_cv_results = pd.DataFrame(cv_records)

wdbc_cv_results.to_csv(
    WDBC_DIR / "results" / "cross_validation_summary.csv",
    index=False,
)

print("\nTraining cross-validation results:")
print(wdbc_cv_results.round(4).to_string(index=False))

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

wdbc_test_predictions = pd.DataFrame({
    "dataset_row": test_idx,
    "true_label": y_test.to_numpy(),
})

test_records = []

for (model_name, feature_group), search in wdbc_searches.items():
    columns = feature_groups[feature_group]
    estimator = search.best_estimator_

    positive_index = list(estimator.classes_).index(1)
    probabilities = estimator.predict_proba(
        X_test[columns]
    )[:, positive_index]

    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    model_id = (
        model_name.lower().replace(" ", "_")
        + "_"
        + ("size" if feature_group == "Size only" else "expanded")
    )

    wdbc_test_predictions[f"{model_id}_prob"] = probabilities
    wdbc_test_predictions[f"{model_id}_pred"] = predictions

    test_records.append({
        "model": model_name,
        "feature_group": feature_group,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

wdbc_test_results = pd.DataFrame(test_records)

wdbc_test_results.to_csv(
    WDBC_DIR / "results" / "test_metrics.csv",
    index=False,
)
wdbc_test_predictions.to_csv(
    WDBC_DIR / "results" / "test_predictions.csv",
    index=False,
)

print("Final held-out test results:")
print(wdbc_test_results.round(4).to_string(index=False))
print("\nTest metrics and predictions saved.")

from sklearn.metrics import f1_score

BOOTSTRAP_REPEATS = 5000
rng = np.random.default_rng(SEED)

true_labels = wdbc_test_predictions["true_label"].to_numpy()
benign_indices = np.flatnonzero(true_labels == 0)
malignant_indices = np.flatnonzero(true_labels == 1)

# Preserve class counts and use identical resamples for every comparison.
bootstrap_indices = [
    np.concatenate([
        rng.choice(
            benign_indices, size=len(benign_indices), replace=True
        ),
        rng.choice(
            malignant_indices, size=len(malignant_indices), replace=True
        ),
    ])
    for _ in range(BOOTSTRAP_REPEATS)
]

bootstrap_records = []

for model_name, prefix in [
    ("Logistic regression", "logistic_regression"),
    ("Random forest", "random_forest"),
]:
    size_predictions = wdbc_test_predictions[
        f"{prefix}_size_pred"
    ].to_numpy()

    expanded_predictions = wdbc_test_predictions[
        f"{prefix}_expanded_pred"
    ].to_numpy()

    observed_difference = (
        f1_score(true_labels, expanded_predictions)
        - f1_score(true_labels, size_predictions)
    )

    differences = np.array([
        f1_score(
            true_labels[indices],
            expanded_predictions[indices],
            zero_division=0,
        )
        - f1_score(
            true_labels[indices],
            size_predictions[indices],
            zero_division=0,
        )
        for indices in bootstrap_indices
    ])

    lower, upper = np.percentile(differences, [2.5, 97.5])

    bootstrap_records.append({
        "model": model_name,
        "F1_improvement": observed_difference,
        "CI_95_lower": lower,
        "CI_95_upper": upper,
    })

bootstrap_results = pd.DataFrame(bootstrap_records)

bootstrap_results.to_csv(
    WDBC_DIR / "results" / "paired_bootstrap_f1.csv",
    index=False,
)

print(bootstrap_results.round(4).to_string(index=False))

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Figure 1: Test performance comparison.
comparison = wdbc_test_results.copy()

comparison["display_name"] = (
    comparison["model"]
    + "\n"
    + comparison["feature_group"].replace({
        "Size only": "Size only",
        "Size + shape + texture": "Expanded features",
    })
)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

colors = ["#9ecae1", "#a1d99b", "#3182bd", "#31a354"]

for axis, metric, title in zip(
    axes,
    ["f1", "recall", "roc_auc"],
    ["Malignant-class F1", "Malignant-class recall", "ROC-AUC"],
):
    bars = axis.bar(
        comparison["display_name"],
        comparison[metric],
        color=colors,
    )

    axis.set_ylim(0, 1.08)
    axis.set_title(title)
    axis.set_ylabel("Score")
    axis.tick_params(axis="x", labelsize=8)

    for bar, value in zip(bars, comparison[metric]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center",
            fontsize=9,
        )

fig.suptitle("Wisconsin diagnostic dataset: held-out test performance")
plt.tight_layout()
plt.savefig(
    WDBC_DIR / "figures" / "test_model_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()


# Figure 2: Confusion matrices for all four models.
fig, axes = plt.subplots(2, 2, figsize=(10, 9))

for axis, (_, row) in zip(
    axes.ravel(), wdbc_test_results.iterrows()
):
    matrix = np.array([
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]],
    ], dtype=int)

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Benign", "Malignant"],
    ).plot(
        ax=axis,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )

    group_label = (
        "Size only"
        if row["feature_group"] == "Size only"
        else "Expanded features"
    )
    axis.set_title(f"{row['model']}\n{group_label}")

plt.tight_layout()
plt.savefig(
    WDBC_DIR / "figures" / "test_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("Saved test_model_comparison.png")
print("Saved test_confusion_matrices.png")

from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

# Figure 3: ROC and precision–recall curves.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

curve_specs = [
    ("logistic_regression_size", "Logistic regression: size", "#9ecae1"),
    ("logistic_regression_expanded", "Logistic regression: expanded", "#08519c"),
    ("random_forest_size", "Random forest: size", "#a1d99b"),
    ("random_forest_expanded", "Random forest: expanded", "#006d2c"),
]

true_labels = wdbc_test_predictions["true_label"].to_numpy()

for prefix, label, color in curve_specs:
    probabilities = wdbc_test_predictions[
        f"{prefix}_prob"
    ].to_numpy()

    RocCurveDisplay.from_predictions(
        true_labels,
        probabilities,
        name=label,
        color=color,
        ax=axes[0],
    )

    PrecisionRecallDisplay.from_predictions(
        true_labels,
        probabilities,
        name=label,
        color=color,
        ax=axes[1],
    )

axes[0].plot(
    [0, 1], [0, 1], "--", color="gray", label="Chance reference"
)
axes[0].set_title("Held-out test ROC curves")
axes[0].legend(fontsize=8, loc="lower right")

prevalence = true_labels.mean()
axes[1].axhline(
    prevalence,
    linestyle="--",
    color="gray",
    label=f"Prevalence reference = {prevalence:.3f}",
)
axes[1].set_title("Held-out test precision–recall curves")
axes[1].legend(fontsize=8, loc="lower left")

plt.tight_layout()
plt.savefig(
    WDBC_DIR / "figures" / "test_roc_pr_curves.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()


# Figure 4: Correlations among training features only.
correlations = X_train.corr()

fig, axis = plt.subplots(figsize=(12, 10))

image = axis.imshow(
    correlations,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)

axis.set_xticks(range(len(correlations.columns)))
axis.set_yticks(range(len(correlations.columns)))

axis.set_xticklabels(
    correlations.columns,
    rotation=90,
    fontsize=7,
)
axis.set_yticklabels(
    correlations.columns,
    fontsize=7,
)

axis.set_title("Training-data feature correlations")
fig.colorbar(image, ax=axis, label="Pearson correlation")

plt.tight_layout()
plt.savefig(
    WDBC_DIR / "figures" / "training_feature_correlations.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

correlations.to_csv(
    WDBC_DIR / "results" / "training_feature_correlations.csv"
)

print("Saved test_roc_pr_curves.png")
print("Saved training_feature_correlations.png")
