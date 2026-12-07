"""Step 1: inspect the historical coverage before cleaning or splitting."""
import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/f1_race_results.csv")
parser.add_argument("--start-year", type=int, default=1990)
args = parser.parse_args()

df = pd.read_csv(args.input, low_memory=False)
df["date"] = pd.to_datetime(df["date"], errors="raise")
required = ["grid", "position", "driver_age", "driver", "constructor", "circuit", "date"]

print("Full dataset shape:", df.shape)
print("Full date range:", df.date.min().date(), "to", df.date.max().date())

windows = []
for year in [1950, 1980, 1990, 2000, 2005, 2010, 2014]:
    s = df.loc[df.year >= year]
    windows.append({
        "start_year": year,
        "rows": len(s),
        "races": s[["year", "round"]].drop_duplicates().shape[0],
        "drivers": s.driver.nunique(),
        "constructors": s.constructor.nunique(),
        "circuits": s.circuit.nunique(),
        "nonpositive_grid": int(s.grid.le(0).sum()),
    })
print("\nWindow comparison:")
print(pd.DataFrame(windows).to_string(index=False))

data = df.loc[df.year.between(args.start_year, 2026)].copy()
print("\nSelected window:", args.start_year, "–", 2026)
print("Shape:", data.shape)
print("Date range:", data.date.min().date(), "to", data.date.max().date())
print("Missing values in candidate features and target:")
print(data[required].isna().sum().to_string())
print("Missing values (all columns):")
print(data.isna().sum().to_string())
print("Duplicate entry IDs:", data.entry_id.duplicated().sum())
print("Duplicate driver-race rows:",
      data.duplicated(["year", "round", "driver"]).sum())
print("Nonpositive grid positions:", data.grid.le(0).sum())
print("Nonpositive result positions:", data.position.le(0).sum())
print("\nRows per season:")
print(data.groupby("year").size().to_string())
print("\nGrid <= 0 status breakdown:")
print(data.loc[data.grid.le(0), "detail"].value_counts().to_string())
print("\nAudit complete. No data modified, encoded, split, or used for training.")
