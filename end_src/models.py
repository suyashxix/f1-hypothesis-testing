"""Slide 2: full-data Ridge regression and model comparisons."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

SEEDS = (42, 43, 44, 45, 46)
RCOND = 1e-10
ALPHAS = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
NUMERIC = ["grid", "driver_age", "year"]
CATEGORICAL = ["driver", "constructor", "circuit"]


def design_matrix(X):
    """Explicit intercept: must also be retained in row sketches."""
    return np.column_stack([np.ones(len(X)), X])


def fit_ols(A, y):
    """Unregularized comparison model."""
    return lstsq(A, y, cond=RCOND, lapack_driver="gelsd", check_finite=False)[0]


def penalty_rows(d, alpha):
    """Exact regularizer, not sampled or sketched; intercept unpenalized."""
    return np.column_stack([np.zeros(d - 1), np.sqrt(alpha) * np.eye(d - 1)])


def fit_ridge(A, y, alpha):
    """Same stable augmented least-squares solver on full and summary data."""
    D = penalty_rows(A.shape[1], alpha)
    return fit_ols(np.vstack([A, D]), np.concatenate([y, np.zeros(len(D))]))


def ridge_objective(A, y, beta, alpha):
    """Unnormalized sum of squared residuals plus one global penalty."""
    residual = A @ beta - y
    return float(residual @ residual + alpha * (beta[1:] @ beta[1:]))


def validation_design(train, valid):
    """Refit preprocessing inside each chronological validation fold."""
    scaler = StandardScaler()
    a = [scaler.fit_transform(train[NUMERIC])]
    b = [scaler.transform(valid[NUMERIC])]
    for col in CATEGORICAL:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        x = encoder.fit_transform(train[[col]])
        z = encoder.transform(valid[[col]])
        keep = np.arange(x.shape[1]) != np.argmax(x.sum(axis=0))
        unknown = z.sum(axis=1) == 0
        x, z = x[:, keep], z[:, keep]
        z[unknown] = x.mean(axis=0)
        a.append(x)
        b.append(z)
    return design_matrix(np.column_stack(a)), design_matrix(np.column_stack(b))


def select_alpha(train, folder):
    """Expanding-window validation entirely inside 1990–2021 training."""
    records = []
    for start, end in [(2014, 2017), (2018, 2021)]:
        past = train[train.year < start]
        valid = train[train.year.between(start, end)]
        assert len(past) and len(valid) and past.date.max() < valid.date.min()
        A, B = validation_design(past, valid)
        y, z = past.position.to_numpy(), valid.position.to_numpy()
        for alpha in ALPHAS:
            beta = fit_ridge(A, y, alpha)
            records.append({"alpha": alpha, "validation_start": start,
                            "validation_end": end, "validation_rows": len(z),
                            "validation_rmse": metrics(z, B @ beta)["rmse"]})
    runs = pd.DataFrame(records)
    scores = runs.groupby("alpha").validation_rmse.mean().sort_index()
    alpha = float(scores.idxmin())
    runs.to_csv(folder / "ridge_validation.csv", index=False)
    print("Training-only validation: mean RMSE across two chronological folds")
    print(scores.to_string(float_format=lambda v: f"{v:.6f}"))
    print(f"Selected Ridge alpha = {alpha:g}", flush=True)
    return alpha


def metrics(y, predictions):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        "r2": float(r2_score(y, predictions)),
        "sse": float(np.sum((y - predictions) ** 2)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    folder = args.data_dir
    with np.load(folder / "encoded_split.npz") as d:
        X_train, X_test = d["X_train"], d["X_test"]
        y_train, y_test = d["y_train"], d["y_test"]
        feature_names = d["feature_names"]
    A_train, A_test = design_matrix(X_train), design_matrix(X_test)
    rows = []
    train_frame = pd.read_csv(folder / "train.csv")

    # Same thread count for later full and summary training timings.
    # Timing excludes file I/O, feature encoding and prediction/scoring.
    with threadpool_limits(limits=1):
        alpha = select_alpha(train_frame, folder)
        # Warm up solver once outside timing.
        fit_ridge(A_train, y_train, alpha)
        for seed in SEEDS:
            t0 = perf_counter()
            beta = fit_ridge(A_train, y_train, alpha)
            elapsed = perf_counter() - t0
            tr = metrics(y_train, A_train @ beta)
            te = metrics(y_test, A_test @ beta)
            rows.append({
                "model": "Ridge", "seed": seed, "train_seconds": elapsed,
                "train_rmse": tr["rmse"], "train_sse": tr["sse"],
                "test_rmse": te["rmse"], "test_r2": te["r2"],
                "test_sse": te["sse"],
            })

        beta_ridge = beta.copy()
        fit_ols(A_train, y_train)
        for seed in SEEDS:
            t0 = perf_counter()
            beta_ols = fit_ols(A_train, y_train)
            elapsed = perf_counter() - t0
            tr = metrics(y_train, A_train @ beta_ols)
            te = metrics(y_test, A_test @ beta_ols)
            rows.append({"model": "OLS", "seed": seed, "train_seconds": elapsed,
                         "train_rmse": tr["rmse"], "train_sse": tr["sse"],
                         "test_rmse": te["rmse"], "test_r2": te["r2"],
                         "test_sse": te["sse"]})

        # Nonlinear comparison: fixed settings, never tuned on test.
        # Ridge is the primary model for all summary experiments.
        for seed in SEEDS:
            model = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=100, max_leaf_nodes=15,
                learning_rate=0.1, l2_regularization=1.0,
                early_stopping=False, random_state=seed,
            )
            t0 = perf_counter()
            model.fit(X_train, y_train)
            elapsed = perf_counter() - t0
            tr = metrics(y_train, model.predict(X_train))
            te = metrics(y_test, model.predict(X_test))
            rows.append({
                "model": "Histogram gradient boosting", "seed": seed,
                "train_seconds": elapsed, "train_rmse": tr["rmse"],
                "train_sse": tr["sse"], "test_rmse": te["rmse"],
                "test_r2": te["r2"], "test_sse": te["sse"],
            })

    runs = pd.DataFrame(rows)
    summary = runs.groupby("model", sort=False).median(numeric_only=True).drop(columns="seed")
    # A no-training baseline: predict the actual starting position.
    grid_train = pd.read_csv(folder / "train.csv")["grid"].to_numpy()
    grid_test = pd.read_csv(folder / "test.csv")["grid"].to_numpy()
    assert len(grid_train) == len(y_train) and len(grid_test) == len(y_test)
    tr, te = metrics(y_train, grid_train), metrics(y_test, grid_test)
    summary.loc["Grid position (naive)"] = {
        "train_seconds": 0.0, "train_rmse": tr["rmse"], "train_sse": tr["sse"],
        "test_rmse": te["rmse"], "test_r2": te["r2"], "test_sse": te["sse"],
    }

    runs.to_csv(folder / "full_model_runs.csv", index=False)
    summary.to_csv(folder / "full_model_summary.csv")
    np.savez_compressed(
        folder / "full_ridge.npz", beta=beta_ridge,
        feature_names=np.concatenate([["intercept"], feature_names]),
        opt=ridge_objective(A_train, y_train, beta_ridge, alpha),
        alpha=alpha,
        T_full=float(summary.loc["Ridge", "train_seconds"]),
        rcond=RCOND,
    )
    print("\nFull model results (median of five runs):")
    print(summary[["train_seconds", "train_rmse", "test_rmse", "test_r2"]].to_string(float_format=lambda v: f"{v:.6f}"))
    print(f"\nRidge parameters: {len(beta_ridge)}")
    print(f"Ridge optimal training objective (SSE + penalty): {ridge_objective(A_train, y_train, beta_ridge, alpha):.6f}")
    print(f"Ridge full training time: {summary.loc['Ridge', 'train_seconds']:.6f} s")
    print("Saved full_model_runs.csv, full_model_summary.csv and full_ridge.npz and ridge_validation.csv.")


if __name__ == "__main__":
    main()
