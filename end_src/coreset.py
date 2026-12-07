"""Slide 5: sensitivity-based weighted Ridge coreset and uniform comparison.

Run from project root: python end_src/coreset.py
Uses the fixed encoded split and alpha from models.py.
"""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models import SEEDS, RCOND, design_matrix, fit_ridge, ridge_objective, metrics
from sampling import SIZES

ROUGH_SIZE = 500  # chosen in advance; weighted uniform draws from training
ROUGH_MODELS = 5
METHODS = ("Uniform", "Sensitivity coreset")
COLORS = {"Uniform": "#777777", "Sensitivity coreset": "#0072B2"}


def weighted_sample(A, y, m, p, rng):
    """With replacement; multiplying rows AND target by sqrt(weight)."""
    idx = rng.choice(len(y), size=m, replace=True, p=p)
    scale = 1 / np.sqrt(m * p[idx])
    return A[idx] * scale[:, None], y[idx] * scale, len(np.unique(idx))


def sensitivity_scores(A, y, alpha, uniform, seed, m):
    """Five cheap rough fits; compute scores from training only.

    Split the global Ridge penalty across n points for the loss fractions.
    This makes sum_i f_i(beta) exactly the full Ridge objective.
    The penalty itself is retained exactly once when fitting any summary.
    """
    n = len(y)
    scores = np.zeros(n)
    objectives = []
    for t in range(ROUGH_MODELS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, m, 901, t]))
        Ar, yr, _ = weighted_sample(A, y, ROUGH_SIZE, uniform, rng)
        rough = fit_ridge(Ar, yr, alpha)
        losses = (A @ rough - y)**2 + alpha * np.dot(rough[1:], rough[1:]) / n
        objective = float(losses.sum())
        objectives.append(objective)
        scores = np.maximum(scores, losses / objective + 1 / n)
    total = float(scores.sum())
    p = scores / total
    return scores, p, total, objectives


def plot_gap(summary, metric, ylabel, title, out):
    fig, ax = plt.subplots(figsize=(8.6, 4.9), layout="constrained")
    for method in METHODS:
        d = summary[summary.method == method].sort_values("m")
        ax.plot(d.m, d[metric], "o-", color=COLORS[method], label=method)
    ax.set(xscale="log", xlabel="Coreset size (sampled rows)", ylabel=ylabel, title=title)
    ax.set_xticks(SIZES, [f"{m:,}" for m in SIZES])
    ax.grid(alpha=.23)
    ax.legend()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("report/figures/endterm"))
    args = parser.parse_args()
    folder, out = args.data_dir, args.fig_dir
    out.mkdir(parents=True, exist_ok=True)
    with np.load(folder / "encoded_split.npz") as d:
        A, B = design_matrix(d["X_train"]), design_matrix(d["X_test"])
        y, z = d["y_train"], d["y_test"]
        train_ids = d["train_ids"]
    with np.load(folder / "full_ridge.npz") as full:
        beta_full, opt = full["beta"], float(full["opt"])
        alpha = float(full["alpha"])
        assert float(full["rcond"]) == RCOND
    assert np.isclose(ridge_objective(A, y, beta_full, alpha), opt)
    n = len(y)
    uniform = np.full(n, 1/n)
    full_test = metrics(z, B @ beta_full)
    full_test_objective = ridge_objective(B, z, beta_full, alpha)
    norm_full = np.linalg.norm(beta_full)
    records, rough_records, full_times, score_records = [], [], [], []
    probabilities = []

    with threadpool_limits(limits=1):
        # Untimed warm-ups.
        fit_ridge(A, y, alpha)
        sensitivity_scores(A, y, alpha, uniform, 1234, SIZES[0])

        for m in SIZES:
            for seed in SEEDS:
                # Full fit plus both methods in randomized order.
                order = np.random.default_rng(np.random.SeedSequence([seed, m, 902])).permutation(3)
                for k in order:
                    if k == 2:
                        start = perf_counter()
                        fit_ridge(A, y, alpha)
                        full_times.append({"m": m, "seed": seed,
                                           "train_seconds": perf_counter()-start})
                        continue
                    method = METHODS[k]
                    rng = np.random.default_rng(np.random.SeedSequence([seed, m, 903, int(k)]))
                    start = perf_counter()
                    if method == "Sensitivity coreset":
                        scores, p, total, objectives = sensitivity_scores(A, y, alpha, uniform, seed, m)
                    else:
                        p = uniform.copy()
                    scores_done = perf_counter()
                    As, ys, unique = weighted_sample(A, y, m, p, rng)
                    built = perf_counter()
                    beta = fit_ridge(As, ys, alpha)
                    done = perf_counter()

                    # Logging and scoring excluded from build/train timing.
                    if method == "Sensitivity coreset":
                        ratios = np.asarray(objectives) / opt
                        rough_records.append({"m": m, "seed": seed, "S": total,
                                              "alpha_max": ratios.max(),
                                              **{f"alpha_{j+1}": ratio for j, ratio in enumerate(ratios)}})
                        probabilities.append(p)
                        score_records.append(pd.DataFrame({"m": m, "seed": seed, "entry_id": train_ids,
                                                           "sensitivity": scores, "probability": p}))
                    train_objective = ridge_objective(A, y, beta, alpha)
                    test_objective = ridge_objective(B, z, beta, alpha)
                    te = metrics(z, B @ beta)
                    records.append({
                        "method": method, "m": m, "seed": seed,
                        "train_objective": train_objective,
                        "train_gap": train_objective / opt - 1,
                        # Exact formula specified in the assignment: denominator TRAIN opt.
                        "test_gap": abs(test_objective / opt - 1),
                        # Additional meaningful comparison on the same held-out rows.
                        "test_relative_gap": abs(test_objective / full_test_objective - 1),
                        "test_rmse": te["rmse"], "test_r2": te["r2"],
                        "parameter_gap": np.linalg.norm(beta-beta_full) / norm_full,
                        "unique_rows": unique,
                        "score_seconds": scores_done-start,
                        "build_seconds": built-start, "train_seconds": done-built,
                        "total_seconds": done-start,
                    })
            print(f"Completed coreset m={m}", flush=True)

    full_runs = pd.DataFrame(full_times)
    full_time = float(full_runs.train_seconds.median())
    runs = pd.DataFrame(records).merge(
        full_runs.rename(columns={"train_seconds": "paired_full_seconds"}),
        on=["m", "seed"], validate="many_to_one")
    runs["paired_speedup"] = runs.paired_full_seconds / runs.total_seconds
    rough = pd.DataFrame(rough_records)
    scores_df = pd.concat(score_records, ignore_index=True)
    summary = runs.groupby(["m", "method"], as_index=False).median(numeric_only=True).drop(columns="seed")
    summary["speedup"] = full_time / summary.total_seconds
    summary["rmse_change_pct"] = (summary.test_rmse / full_test["rmse"] - 1) * 100
    summary["r2_change"] = summary.test_r2 - full_test["r2"]
    assert len(runs) == len(SIZES)*len(SEEDS)*2
    assert len(rough) == len(SIZES)*len(SEEDS)
    assert runs.train_gap.min() > -1e-8
    assert np.allclose(scores_df.groupby(["m", "seed"]).probability.sum(), 1)

    runs.to_csv(folder / "coreset_runs.csv", index=False)
    summary.to_csv(folder / "coreset_summary.csv", index=False)
    rough.to_csv(folder / "coreset_rough_models.csv", index=False)
    scores_df.to_csv(folder / "coreset_sensitivities.csv", index=False)
    full_runs.to_csv(folder / "coreset_full_times.csv", index=False)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    p_all = np.concatenate(probabilities)
    fig, ax = plt.subplots(figsize=(8.6, 4.9), layout="constrained")
    ax.hist(p_all, bins=np.geomspace(p_all.min(), p_all.max()*1.00001, 45),
            color=COLORS["Sensitivity coreset"], edgecolor="white")
    ax.axvline(1/n, linestyle="--", color="black", label="Uniform probability")
    ax.set(xscale="log", xlabel="Sampling probability $s_i/S$", ylabel="Count (pooled across builds)",
           title="Distribution of sensitivity-based sampling probabilities")
    ax.legend()
    fig.savefig(out / "sensitivity_histogram.png", dpi=220)
    plt.close(fig)
    plot_gap(summary, "train_gap", "Relative training objective gap",
             "Plot 3: Training objective gap vs coreset size", out / "plot3_train_gap.png")
    plot_gap(summary, "test_gap", "Absolute gap vs full training objective",
             "Plot 4: Test objective gap (assignment definition)", out / "plot4_test_gap.png")
    plot_gap(summary, "parameter_gap", "Relative L2 parameter difference",
             "Plot 5: Model difference vs coreset size", out / "plot5_model_gap.png")
    plot_gap(summary, "test_relative_gap", "Absolute relative test objective gap",
             "Supplement: Test objective vs full model on test", out / "test_gap_same_holdout.png")

    print(f"\nRidge alpha={alpha:g}; training opt={opt:.6f}; full test objective={full_test_objective:.6f}")
    print(f"Rough fits: {ROUGH_MODELS} x {ROUGH_SIZE} draws per build.")
    print(f"Largest rough-model alpha_t across all builds: {rough.alpha_max.max():.6f}")
    print(f"Median per-build largest alpha_t: {rough.alpha_max.median():.6f}")
    print(f"Total sensitivity S: median={rough.S.median():.6f}; range={rough.S.min():.6f}–{rough.S.max():.6f}")
    print("Sampling probability quantiles (min, 25%, median, 75%, max):",
          np.quantile(p_all, [0,.25,.5,.75,1]))
    print(f"Full training time: {full_time:.6f}s (median of {len(full_runs)} interleaved fits)")
    for col in ("train_gap", "test_gap", "test_relative_gap", "parameter_gap", "test_rmse", "speedup"):
        print(f"\nMedian {col}:")
        print(summary.pivot(index="m", columns="method", values=col).round(6).to_string())
    print("\nEmpirical log-log slopes (negative means decay):")
    for method in METHODS:
        d = summary[summary.method == method].sort_values("m")
        for col in ("train_gap", "parameter_gap"):
            slope = np.polyfit(np.log(d.m), np.log(np.maximum(d[col], 1e-15)), 1)[0]
            print(f"  {method}, {col}: {slope:.3f}")
    print("\nPreselected m=4000:")
    print(summary.loc[summary.m == 4000, ["method", "test_rmse", "test_r2", "train_gap",
                                        "parameter_gap", "build_seconds", "train_seconds",
                                        "total_seconds", "speedup", "paired_speedup"]].round(6).to_string(index=False))
    print("\nSaved coreset CSVs, sensitivity histogram and Plots 3–5.")


if __name__ == "__main__":
    main()
