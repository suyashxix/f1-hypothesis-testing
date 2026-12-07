"""Step 2: deterministic cleaning and fixed chronological train/test split."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, default=Path("data/f1_race_results.csv"))
parser.add_argument("--output", type=Path, default=Path("data"))
args = parser.parse_args()

# Retain only race identifiers, pre-race features, and the target.
columns = [
    "entry_id", "date", "year", "round",
    "grid", "driver_age", "driver", "constructor", "circuit", "position",
]
race_key = ["date", "year", "round"]
df = pd.read_csv(args.input, usecols=columns, parse_dates=["date"])

# Apply fixed eligibility rules; no data-dependent preprocessing.
df = df.loc[df.year.between(1990, 2026)].copy()
before = len(df)
assert not df[columns].isna().any().any(), "Unexpected missing required values"
assert df.entry_id.is_unique, "Duplicate entry IDs"
assert not df.duplicated(["year", "round", "driver"]).any()
assert (df.position > 0).all(), "Invalid finishing positions"

# Zero is not a valid numeric grid rank and can mean a pit-lane start
# or no conventional starting position. Exclude these ambiguous entries.
df = df.loc[df.grid > 0, columns].sort_values(
    race_key + ["entry_id"]
).reset_index(drop=True)

# Freeze the cutoff at the season boundary; the 2022–2026 holdout is
# unchanged from the earlier experiment. No random resplitting.
train = df.loc[df.year <= 2021].copy()
test = df.loc[df.year >= 2022].copy()

assert train.date.max() < test.date.min(), "Overlapping race dates"
assert set(train.entry_id).isdisjoint(test.entry_id)
assert len(train) + len(test) == len(df)

info = {
    "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
    "window": [1990, 2026],
    "eligibility": "grid > 0; all recorded finishing positions retained",
    "rows_before": before,
    "removed": before - len(df),
    "rows_after": len(df),
    "train_rows": len(train),
    "test_rows": len(test),
    "train_races": len(train[race_key].drop_duplicates()),
    "test_races": len(test[race_key].drop_duplicates()),
    "train_start": str(train.date.min().date()),
    "train_end": str(train.date.max().date()),
    "test_start": str(test.date.min().date()),
    "test_end": str(test.date.max().date()),
    "columns": columns,
    "holdout": "fixed 2022–2026 season boundary",
}
args.output.mkdir(parents=True, exist_ok=True)
info_path = args.output / "split_info.json"
if info_path.exists():
    previous = json.loads(info_path.read_text())
    # Allow equivalent metadata from the earlier extension script.
    if any(previous.get(k) != v for k, v in info.items() if k != "holdout"):
        raise RuntimeError("A different split already exists; use a new output directory.")

train.to_csv(args.output / "train.csv", index=False)
test.to_csv(args.output / "test.csv", index=False)
info_path.write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
print(f"Train: {len(train)/len(df):.2%} | Test: {len(test)/len(df):.2%}")
print(f"Saved fixed split to {args.output}. No encoding or training performed.")
