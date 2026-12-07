from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/ridge_validation.csv")

scores = df.groupby("alpha")["validation_rmse"].mean()

best_alpha = scores.idxmin()

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.plot(scores.index, scores.values, "o-", color="#0072B2")

ax.axvline(
    best_alpha,
    linestyle="--",
    color="#D55E00",
    label=f"Selected alpha = {best_alpha:g}"
)

ax.set_xscale("log")
ax.set_xlabel("Regularisation strength (λ)")
ax.set_ylabel("Mean validation RMSE")
ax.set_title("Ridge Hyperparameter Selection")
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

out = Path("report/figures/endterm")
out.mkdir(parents=True, exist_ok=True)

fig.savefig(out / "ridge_validation.png", dpi=220)
plt.show()