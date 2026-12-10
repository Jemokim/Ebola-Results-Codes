"""Figure 4.4: lead-time RMSE with quantile bands."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Paths and variants
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

VARIANTS = [
    "rapid_control", "slow_control", "early_control", "high_transmission",
    "extreme_outbreak", "moderate_control", "multiple_waves",
]

# Load all per-variant, multi-seed result files
frames = []
missing = []
for v in VARIANTS:
    f = RESULTS_DIR / f"{v}_multi_seed.csv"
    if f.exists():
        frames.append(pd.read_csv(f))
    else:
        missing.append(str(f))

if missing:
    print("[warn] Missing files:")
    for m in missing:
        print("   ", m)

if not frames:
    raise SystemExit("No *_multi_seed.csv found in results/. Check RESULTS_DIR.")

df = pd.concat(frames, ignore_index=True)

# Normalise RMSE by each variant's 95th-percentile RMSE (proxy for peak)
peaks = df.groupby("variant")["RMSE"].quantile(0.95).to_dict()
df["RMSE_norm"] = df.apply(lambda r: r["RMSE"] / peaks[r["variant"]], axis=1)

h = sorted(df["horizon"].unique())

# Figure
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Panel (a): normalised RMSE
ax = axes[0]
med, q25, q75 = [], [], []
for hh in h:
    g = df[df["horizon"] == hh]["RMSE_norm"]
    med.append(g.median())
    q25.append(g.quantile(0.25))
    q75.append(g.quantile(0.75))

ax.plot(h, med, "-o", color="C0", label="median")
ax.fill_between(h, q25, q75, color="C0", alpha=0.25, label="25–75% band")
ax.set_xlabel("Forecast horizon (days)")
ax.set_ylabel("RMSE / variant peak")
ax.set_title("(a) Normalized lead-time error, all variants")
ax.set_xticks(h)
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

# Panel (b): PICP
ax = axes[1]
med, q25, q75 = [], [], []
for hh in h:
    g = df[df["horizon"] == hh]["PICP"]
    med.append(g.median())
    q25.append(g.quantile(0.25))
    q75.append(g.quantile(0.75))

ax.plot(h, med, "-s", color="C1", label="median PICP")
ax.fill_between(h, q25, q75, color="C1", alpha=0.25, label="25–75% band")
ax.axhline(0.90, color="k", ls="--", lw=1, label="nominal 0.90")
ax.set_xlabel("Forecast horizon (days)")
ax.set_ylabel("PICP")
ax.set_title("(b) Coverage vs horizon")
ax.set_ylim(0, 1.05)
ax.set_xticks(h)
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

plt.tight_layout()

# Save PNG (for quick viewing) and PDF (for LaTeX)
out_png = FIGURES_DIR / "fig_4_4_leadtime_error.png"
out_pdf = FIGURES_DIR / "fig_4_4_leadtime_error.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
plt.close()

print(f"[out] {out_png}")
print(f"[out] {out_pdf}")