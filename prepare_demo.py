import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

# Load the actual Instacart product categories
products = pd.read_csv(
    ROOT / "data/raw/products.csv"
)

aisles = pd.read_csv(
    ROOT / "data/raw/aisles.csv"
)

departments = pd.read_csv(
    ROOT / "data/raw/departments.csv"
)

# Load the processed training dataset
df = pd.read_csv(
    ROOT / "data/processed/model_features.csv"
)

# Keep valid aisle-department combinations
# represented in the processed dataset
categories = (
    products[["aisle_id", "department_id"]]
    .drop_duplicates()
    .merge(aisles, on="aisle_id")
    .merge(departments, on="department_id")
    .merge(
        df[["aisle_id", "department_id"]]
        .drop_duplicates(),
        on=["aisle_id", "department_id"],
    )
)

categories = categories.sort_values(
    ["department", "aisle"]
)

categories.to_csv(
    OUTPUTS / "product_categories.csv",
    index=False,
)

# Load the trained model
artifact = joblib.load(
    ROOT / "models/reorder_model.joblib"
)

model = artifact["model"]
features = artifact["features"]

# Reproduce the original user-disjoint split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(
        df,
        df["target_reordered"],
        groups=df["user_id"],
    )
)

test = df.iloc[test_idx]

X_test = test[features].to_numpy(dtype=float)
y_test = test["target_reordered"]

predictions = model.predict(X_test)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1],
).ravel()

# Calculate additional evaluation details
details = {
    "baseline_accuracy": float((y_test == 0).mean()),
    "actual_reorder_rate": float(y_test.mean()),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
}

with open(
    OUTPUTS / "evaluation_details.json", "w"
) as f:
    json.dump(details, f, indent=2)

print("Product categories exported!")
print("Evaluation details exported!")
print(details)