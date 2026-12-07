"""Slides 3–4: row sampling and CountSketch, with one fixed Ridge model."""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from models import SEEDS, RCOND, design_matrix, fit_ridge, ridge_objective, penalty_rows, metrics

SIZES = (500, 1000, 2000, 4000, 6000, 8000, 10000)
# Fixed before this experiment; rank used only to compute sampling probabilities.
RSVD_RANK = 30
RSVD_OVERSAMPLE = 10
RSVD_POWER_ITERS = 1
RSVD_UNIFORM_MIX = 0.10
METHODS = ("Uniform", "Row norm", "Leverage", "CountSketch", "Randomized SVD")
COLORS = dict(zip(METHODS, ["#777777", "#0072B2", "#D55E00", "#009E73", "#AA4499"]))


def build_summary(A, y, m, method, rng, alpha):
    """Return summary design/target. All score computation is timed here."""
    n = len(y)
    if method == "CountSketch":
        buckets = rng.integers(0, m, size=n)
        signs = rng.choice([-1.0, 1.0], size=n)
        S = csr_matrix((signs, (buckets, np.arange(n))), shape=(m, n))
        return S @ A, S @ y, np.nan

    if method == "Uniform":
        p = np.full(n, 1.0 / n)
    elif method == "Row norm":
        scores = np.einsum("ij,ij->i", A, A)
        p = scores / scores.sum()
    elif method in ("Leverage", "Randomized SVD"):
        # Leverage of the augmented regularized residual design.
        # Only data rows are sampled; penalty rows are retained exactly.
        D = penalty_rows(A.shape[1], alpha)
        C = np.vstack([np.column_stack([A, y]),
                       np.column_stack([D, np.zeros(len(D))])])
        if method == "Leverage":
            Q, _ = qr(C, mode="economic", check_finite=False)
            scores = np.einsum("ij,ij->i", Q[:n], Q[:n])
            p = scores / scores.sum()
        else:
            # Approximate the leading left singular subspace of the SAME
            # augmented matrix. No features are removed from the actual fit.
            U, _, _ = randomized_svd(
                C, n_components=RSVD_RANK, n_oversamples=RSVD_OVERSAMPLE,
                n_iter=RSVD_POWER_ITERS,
                random_state=int(rng.integers(0, 2**32 - 1)),
            )
            scores = np.einsum("ij,ij->i", U[:n], U[:n])
            # A small uniform mixture guards against missing directions and
            # makes every training row eligible for importance sampling.
            p = (1 - RSVD_UNIFORM_MIX) * scores / scores.sum() + RSVD_UNIFORM_MIX / n
    else:
        raise ValueError(method)

    # All sampling approaches draw m rows with replacement, then rescale.
    idx = rng.choice(n, size=m, replace=True, p=p)
    scale = 1.0 / np.sqrt(m * p[idx])
    return A[idx] * scale[:, None], y[idx] * scale, len(np.unique(idx))


def plot_results(runs, summary, full_rmse, full_time, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 4.9), layout="constrained")
    for method in METHODS:
        d = summary[summary.method == method].sort_values("m")
        med = d.test_rmse.to_numpy()
        ax.errorbar(d.m, med, yerr=[med-d.rmse_min.to_numpy(), d.rmse_max.to_numpy()-med],
                    marker="o", linewidth=1.6, capsize=3, label=method, color=COLORS[method])
    ax.axhline(full_rmse, color="black", linestyle="--", label=f"Full Ridge ({full_rmse:.3f})")
    ax.set(xlabel="Summary size (rows or sketch buckets)", ylabel="Test RMSE (positions)",
           title="Plot 1: Predictive performance vs summary size", xscale="log")
    ax.set_xticks(SIZES, [f"{m:,}" for m in SIZES])
    ax.grid(alpha=.22)
    ax.legend(ncol=2)
    fig.savefig(out / "plot1_rmse.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 5.1), layout="constrained")
    for method in METHODS:
        d = summary[summary.method == method].sort_values("m")
        ax.plot(d.m, 1000*d.total_seconds, "o-", label=f"{method}: build + train", color=COLORS[method])
        if method != "Uniform":
            ax.plot(d.m, 1000*d.train_seconds, "--", color=COLORS[method],
                    label=f"{method}: train only", alpha=.8)
    ax.axhline(1000*full_time, color="black", linestyle=":", linewidth=2, label="Full Ridge training")
    ax.set(xlabel="Summary size (rows or sketch buckets)", ylabel="Median time (ms)",
           title="Plot 2: Training and end-to-end time", xscale="log", yscale="log")
    ax.set_xticks(SIZES, [f"{m:,}" for m in SIZES])
    ax.grid(alpha=.22, which="both")
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(out / "plot2_time.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("report/figures/endterm"))
    args = parser.parse_args()
    folder = args.data_dir
    with np.load(folder / "encoded_split.npz") as d:
        A, B = design_matrix(d["X_train"]), design_matrix(d["X_test"])
        y, z = d["y_train"], d["y_test"]
    with np.load(folder / "full_ridge.npz") as full:
        beta_full, opt = full["beta"], float(full["opt"])
        alpha = float(full["alpha"])
        if "rcond" not in full or float(full["rcond"]) != RCOND:
            raise RuntimeError("Run the updated models.py first; solver tolerance must match.")
    full_rmse = metrics(z, B @ beta_full)["rmse"]
    full_r2 = metrics(z, B @ beta_full)["r2"]
    assert np.isclose(ridge_objective(A, y, beta_full, alpha), opt)

    records, full_times = [], []
    with threadpool_limits(limits=1):
        fit_ridge(A, y, alpha)  # warm-up, not timed
        # Warm up each construction path, too; not included in timings.
        for method in METHODS:
            As, ys, _ = build_summary(A, y, SIZES[0], method,
                                      np.random.default_rng(987), alpha)
            fit_ridge(As, ys, alpha)

        # Interleave full fits with the summary fits in each repetition.
        for m in SIZES:
            for seed in SEEDS:
                # Rotate method order to reduce timing-order bias.
                order = np.random.default_rng(seed + m).permutation(len(METHODS) + 1)
                for k in order:
                    if k == len(METHODS):
                        t0 = perf_counter()
                        fit_ridge(A, y, alpha)
                        full_times.append({"m": m, "seed": seed,
                                           "train_seconds": perf_counter()-t0})
                        continue
                    method = METHODS[k]
                    rng = np.random.default_rng(np.random.SeedSequence([seed, m, int(k)]))
                    start = perf_counter()
                    As, ys, unique = build_summary(A, y, m, method, rng, alpha)
                    built = perf_counter()
                    beta = fit_ridge(As, ys, alpha)
                    done = perf_counter()
                    # Test data is used only after fitting, for scoring.
                    te = metrics(z, B @ beta)
                    records.append({
                        "method": method, "m": m, "seed": seed,
                        "test_rmse": te["rmse"], "test_r2": te["r2"],
                        "train_gap": ridge_objective(A, y, beta, alpha)/opt-1,
                        "unique_sampled_rows": unique,
                        "build_seconds": built-start, "train_seconds": done-built,
                        "total_seconds": done-start,
                    })
            print(f"Completed m={m}", flush=True)

    full_runs = pd.DataFrame(full_times)
    full_time = float(full_runs.train_seconds.median())
    runs = pd.DataFrame(records).merge(
        full_runs.rename(columns={"train_seconds": "paired_full_seconds"}),
        on=["m", "seed"], validate="many_to_one")
    runs["paired_speedup"] = runs.paired_full_seconds / runs.total_seconds
    grouped = runs.groupby(["method", "m"], sort=False)
    summary = grouped[["test_rmse", "test_r2", "train_gap", "unique_sampled_rows",
                       "build_seconds", "train_seconds", "total_seconds",
                       "paired_full_seconds", "paired_speedup"]].median().reset_index()
    ranges = grouped.test_rmse.agg(rmse_min="min", rmse_max="max").reset_index()
    summary = summary.merge(ranges, on=["method","m"])
    summary = summary.merge(grouped.total_seconds.agg(
        total_min="min", total_max="max").reset_index(), on=["method", "m"])
    summary["speedup"] = full_time / summary.total_seconds
    summary["rmse_change_pct"] = (summary.test_rmse/full_rmse-1)*100
    summary["r2_change"] = summary.test_r2-full_r2
    runs.to_csv(folder / "sampling_runs.csv", index=False)
    summary.to_csv(folder / "sampling_summary.csv", index=False)
    full_runs.to_csv(folder / "sampling_full_times.csv", index=False)
    plot_results(runs, summary, full_rmse, full_time, args.fig_dir)

    print(f"\nFull Ridge (alpha={alpha:g}): RMSE={full_rmse:.6f}, R2={full_r2:.6f}, T_full={full_time:.6f}s")
    print(f"Interleaved full fits: {len(full_runs)}, min–max "
          f"{full_runs.train_seconds.min():.6f}–{full_runs.train_seconds.max():.6f}s")
    print(f"Randomized SVD: rank={RSVD_RANK}, oversampling={RSVD_OVERSAMPLE}, "
          f"power iterations={RSVD_POWER_ITERS}, uniform mixture={RSVD_UNIFORM_MIX:.0%}")
    print("\nMedian test RMSE:")
    print(summary.pivot(index="m", columns="method", values="test_rmse").round(4).to_string())
    print("\nMedian end-to-end speed-up (T_full / median total):")
    print(summary.pivot(index="m", columns="method", values="speedup").round(3).to_string())
    fixed = summary[summary.m == 4000].set_index("method").reindex(METHODS)
    print("\nSpeed-up table at preselected m=4000:")
    print(fixed[["build_seconds","train_seconds","total_seconds","speedup","paired_speedup","test_rmse","test_r2"]].round(6).to_string())
    print("\nSaved sampling CSVs and Plot 1 / Plot 2.")


if __name__ == "__main__":
    main()

