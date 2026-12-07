"""Step 4: encode the fixed 1990–2026 split without fitting on test data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["grid", "driver_age", "year"]
CATEGORICAL = ["driver", "constructor", "circuit"]
TARGET = "position"

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", type=Path, default=Path("data"))
args = parser.parse_args()
folder = args.data_dir

train = pd.read_csv(folder / "train.csv")
test = pd.read_csv(folder / "test.csv")
split = json.loads((folder / "split_info.json").read_text())
assert len(train) == split["train_rows"]
assert len(test) == split["test_rows"]
assert set(train.entry_id).isdisjoint(test.entry_id)
assert train.date.max() < test.date.min()

# 1. Standardize numerical features using TRAINING statistics.
scaler = StandardScaler()
train_blocks = [scaler.fit_transform(train[NUMERIC])]
test_blocks = [scaler.transform(test[NUMERIC])]
feature_names = NUMERIC.copy()
category_info = {}

# 2. Fit categorical vocabularies on TRAINING data only.
for column in CATEGORICAL:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_full = encoder.fit_transform(train[[column]])
    test_full = encoder.transform(test[[column]])
    categories = encoder.categories_[0]

    # Drop a reference category to avoid perfect multicollinearity with
    # the intercept. Use the most frequent training category.
    reference_index = int(np.argmax(train_full.sum(axis=0)))
    keep = np.arange(len(categories)) != reference_index
    train_encoded = train_full[:, keep].copy()
    test_encoded = test_full[:, keep].copy()

    # A category absent from training has no estimated individual effect.
    # Use the pooled TRAINING category frequencies, not test statistics.
    unknown = test_full.sum(axis=1) == 0
    frequencies = train_encoded.mean(axis=0)
    test_encoded[unknown] = frequencies

    train_blocks.append(train_encoded)
    test_blocks.append(test_encoded)
    feature_names.extend([f"{column}={value}" for value in categories[keep]])
    category_info[column] = {
        "training_categories": categories.tolist(),
        "reference": str(categories[reference_index]),
        "encoded_columns": int(keep.sum()),
        "unknown_fallback": frequencies.tolist(),
    }

# 3. Form the final feature matrices and target vectors.
X_train = np.column_stack(train_blocks).astype(np.float64)
X_test = np.column_stack(test_blocks).astype(np.float64)
y_train = train[TARGET].to_numpy(dtype=np.float64)
y_test = test[TARGET].to_numpy(dtype=np.float64)
assert X_train.shape[1] == X_test.shape[1] == len(feature_names)
assert all(np.isfinite(a).all() for a in (X_train, X_test, y_train, y_test))

# Useful for least squares, leverage scores and coefficient comparisons.
A_train = np.column_stack([np.ones(len(X_train)), X_train])
rank = int(np.linalg.matrix_rank(A_train))

np.savez_compressed(
    folder / "encoded_split.npz",
    X_train=X_train, X_test=X_test,
    y_train=y_train, y_test=y_test,
    train_ids=train.entry_id.to_numpy(), test_ids=test.entry_id.to_numpy(),
    feature_names=np.asarray(feature_names, dtype=str),
)
metadata = {
    "source_sha256": split["source_sha256"],
    "numeric_features": NUMERIC,
    "numeric_mean": scaler.mean_.tolist(),
    "numeric_scale": scaler.scale_.tolist(),
    "categories": category_info,
    "feature_names": feature_names,
    "X_train_shape": list(X_train.shape),
    "X_test_shape": list(X_test.shape),
    "training_design_rank_with_intercept": rank,
    "encoded_cells_total": int(X_train.size + X_test.size),
    "encoded_cells_training": int(X_train.size),
}
(folder / "encoding_info.json").write_text(json.dumps(metadata, indent=2))

print("Numerical columns:", len(NUMERIC))
for col, info in category_info.items():
    print(f"{col}: {len(info['training_categories'])} training categories -> "
          f"{info['encoded_columns']} columns; reference={info['reference']}")
print("X_train:", X_train.shape)
print("X_test: ", X_test.shape)
print("y_train:", y_train.shape)
print("y_test: ", y_test.shape)
print(f"Training design with intercept: rank {rank} / {A_train.shape[1]}")
print(f"Encoded cells: {X_train.size + X_test.size:,} (training only: {X_train.size:,})")
print(f"Meets 3M dataset requirement: {X_train.size + X_test.size >= 3_000_000}")
print("Saved encoded_split.npz and encoding_info.json. No model trained.")
