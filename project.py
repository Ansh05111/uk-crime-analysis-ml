# ============================================================
# UK POLICE CRIME DATA ANALYSIS
# Dataset: City of London Street-Level Crime, August 2026
# Models: Logistic Regression, Decision Tree, Random Forest,
#         Gradient Boosting, and SVM (five supervised classifiers)
# ============================================================

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    cross_validate
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

sns.set_theme(style="whitegrid")
MIN_CLASS = 10  # Rare crime types are grouped into "Other crime".


def finish(name):
    """Tidy, save, and display the current plot."""
    plt.tight_layout()
    plt.savefig(name, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()


def find_dataset(pattern="2026-08-city-of-london-street*.csv"):
    """Search the usual folders (and their subfolders) for the CSV file."""
    home = Path.home()
    search_dirs = [
        Path.cwd(),
        home / "OneDrive" / "Desktop",
        home / "Desktop",
        home / "Downloads",
        home / "OneDrive" / "Documents",
        home / "Documents",
    ]
    # Check directly inside each folder first, as this is fast.
    for folder in search_dirs:
        match = next(folder.glob(pattern), None)
        if match:
            return match
    # Then look in subfolders (skip the current folder, which could be huge).
    for folder in search_dirs[1:]:
        match = next(folder.rglob(pattern), None)
        if match:
            return match

    # Not found automatically: ask for the path.
    print(f"Could not find a file matching {pattern}")
    typed = input("Paste the full path of the CSV file: ").strip().strip('"')
    if Path(typed).is_file():
        return Path(typed)
    raise SystemExit(
        "File not found. If you downloaded a .zip from police.uk, "
        "right-click it, choose 'Extract All', and run the script again."
    )


# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------
FILE = find_dataset()
print("Loading:", FILE)
df = pd.read_csv(FILE)

print("========== ORIGINAL DATASET ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nMissing values before cleaning:\n", df.isnull().sum())
print("Duplicate rows before cleaning:", df.duplicated().sum())

# ------------------------------------------------------------
# 2. DATA CLEANING
# ------------------------------------------------------------
df.columns = df.columns.str.strip()
df = df.replace(r"^\s*$", np.nan, regex=True)

for col in ["Longitude", "Latitude"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["Crime type", "Longitude", "Latitude"]).copy()

# Remove duplicate Crime IDs only; keep records without an ID.
if "Crime ID" in df.columns:
    has_id = df["Crime ID"].notna()
    df = pd.concat([
        df.loc[has_id].drop_duplicates(subset=["Crime ID"]),
        df.loc[~has_id]
    ], ignore_index=True)
else:
    df = df.drop_duplicates()

# Keep valid broad UK coordinates.
df = df[
    df["Longitude"].between(-8.5, 2.5)
    & df["Latitude"].between(49.5, 61.5)
].copy()

# Merge rare crime types into "Other crime".
rare = df["Crime type"].value_counts()
rare = rare[rare < MIN_CLASS].index
df["Crime type"] = df["Crime type"].replace(dict.fromkeys(rare, "Other crime"))

df = df.reset_index(drop=True)
df.to_csv("cleaned_crime_data.csv", index=False)

print("\n========== CLEANED DATASET ==========")
print("Cleaned shape:", df.shape)
print("Crime types:", df["Crime type"].nunique())
print(df["Crime type"].value_counts())
print("\nMissing values after cleaning:\n", df.isnull().sum())

# ------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------
# Plot 1: distribution of crime types.
plt.figure(figsize=(11, 5))
df["Crime type"].value_counts().plot(kind="bar", title="Distribution of Crime Types")
plt.xlabel("Crime type")
plt.ylabel("Number of records")
plt.xticks(rotation=45, ha="right")
finish("eda_crime_types.png")

# Plot 2: outcomes, when the dataset contains this column.
if "Last outcome category" in df.columns:
    plt.figure(figsize=(11, 5))
    df["Last outcome category"].fillna("Unknown").value_counts().head(10).plot(
        kind="bar", title="Top 10 Crime Outcomes"
    )
    plt.xlabel("Outcome category")
    plt.ylabel("Number of records")
    plt.xticks(rotation=45, ha="right")
    finish("eda_outcomes.png")

# Plot 3: geographic distribution, zoomed to the London region for readability.
plt.figure(figsize=(8, 6))
plt.scatter(df["Longitude"], df["Latitude"], alpha=0.5, s=15)
plt.title("Geographic Distribution of Crime Records")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.xlim(-0.20, 0.05)
plt.ylim(51.45, 51.60)
finish("eda_map.png")

# Plot 4: crime type by the eight most frequent LSOA areas.
if "LSOA name" in df.columns:
    top_areas = df["LSOA name"].dropna().value_counts().head(8).index
    if len(top_areas):
        cross_tab = pd.crosstab(
            df.loc[df["LSOA name"].isin(top_areas), "LSOA name"],
            df.loc[df["LSOA name"].isin(top_areas), "Crime type"]
        )
        plt.figure(figsize=(12, 6))
        sns.heatmap(cross_tab, annot=True, fmt="d", cmap="YlOrRd")
        plt.title("Crime Type by Top 8 LSOA Areas")
        plt.xlabel("Crime type")
        plt.ylabel("LSOA area")
        finish("eda_lsoa_by_type.png")

# ------------------------------------------------------------
# 4. PREPARE DATA FOR THE MODELS
# ------------------------------------------------------------
possible_features = ["Month", "Longitude", "Latitude", "Reported by", "LSOA name"]
features = [
    col for col in possible_features
    if col in df.columns and df[col].nunique(dropna=True) > 1
]
dropped_features = [
    col for col in possible_features
    if col in df.columns and col not in features
]

print("\nFeatures used:", features)
print("Columns dropped (constant or empty):", dropped_features)

X = df[features].copy()
y = df["Crime type"].copy()

numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = [col for col in features if col not in numeric_cols]

for col in categorical_cols:
    X[col] = X[col].fillna("Unknown").astype(str)

# Scale numeric columns and encode text columns for the classifiers.
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_cols),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ],
    sparse_threshold=0
)

# ------------------------------------------------------------
# 5. TRAIN AND EVALUATE: every model gets the same data splits
# ------------------------------------------------------------
class_labels = sorted(y.unique())

models = {
    "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    # Gradient Boosting has no class_weight option, so compare Macro F1 too.
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
    "SVM": CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"), method="sigmoid", cv=3),
}

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scoring = {"acc": "accuracy", "bal": "balanced_accuracy", "f1": "f1_macro"}

rows, per_class_f1, fitted, preds = [], {}, {}, {}
for name, clf in models.items():
    model = make_pipeline(preprocessor, clf)
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)
    fitted[name], preds[name] = model, pred
    weighted = dict(average="weighted", zero_division=0)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, **weighted),
        "Recall": recall_score(y_test, pred, **weighted),
        "F1 Score": f1_score(y_test, pred, **weighted),
        "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
        "Balanced Acc": balanced_accuracy_score(y_test, pred),
        "Log Loss": log_loss(y_test, prob, labels=model.classes_),
        "CV Accuracy": scores["test_acc"].mean(),
        "CV Accuracy SD": scores["test_acc"].std(),
        "CV Balanced Acc": scores["test_bal"].mean(),
        "CV Macro F1": scores["test_f1"].mean(),
    })
    per_class_f1[name] = f1_score(y_test, pred, average=None, labels=class_labels, zero_division=0)
    print(f"\n========== {name.upper()} ==========")
    print(classification_report(y_test, pred, zero_division=0))

# ------------------------------------------------------------
# 6. COMPARE CLASSIFIERS
# ------------------------------------------------------------
results_df = pd.DataFrame(rows)
print("\n========== MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))
results_df.to_csv("model_comparison.csv", index=False)

results_df.set_index("Model")[["CV Accuracy", "CV Balanced Acc", "CV Macro F1"]].plot(
    kind="bar", figsize=(12, 6), ylim=(0, 1))
plt.title("Cross-validated Comparison of Classifiers")
plt.ylabel("Score")
plt.xticks(rotation=15, ha="right")
finish("model_comparison.png")

# ------------------------------------------------------------
# 7. EXTRA OUTPUTS
# ------------------------------------------------------------
cm = confusion_matrix(y_test, preds["Gradient Boosting"], labels=class_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_labels, yticklabels=class_labels)
plt.title("Confusion Matrix - Gradient Boosting")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(rotation=45, ha="right")
finish("confusion_matrix_gradient_boosting.png")

boost = fitted["Gradient Boosting"]
importance = {}
for fname, value in zip(boost[0].get_feature_names_out(), boost[-1].feature_importances_):
    original = fname.split("__")[1]
    for col in categorical_cols:
        if original.startswith(col):
            original = col
    importance[original] = importance.get(original, 0) + value
print("\nGradient Boosting feature importance:")
for key, value in sorted(importance.items(), key=lambda kv: -kv[1]):
    print(f"  {key}: {value:.3f}")

pd.DataFrame(per_class_f1, index=class_labels).round(2).to_csv("per_class_f1.csv")

plt.figure(figsize=(8, 4))
plt.bar(results_df["Model"], results_df["Log Loss"])
plt.ylabel("Log loss (lower is better)")
plt.title("Log Loss on the Shared Test Set")
plt.xticks(rotation=20, ha="right")
finish("log_loss_comparison.png")
