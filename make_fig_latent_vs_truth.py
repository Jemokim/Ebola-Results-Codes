"""
Figure 4.2 (revised): inferred latent infectious stock I(t) vs the TRUE
simulated I(t), with the true new-exposure stream and observed daily cases
shown for reference.

Replaces the previous "I(t) vs Y_t only" figure, per supervisor comment 4.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import reset_seed, SEED, make_config, DEVICE
from data_io import load_truth_obs, prepare, to_tensors
from model import EbolaHybrid
from run_experiment import train, mc_forecast

reset_seed(SEED)

# ---------- One representative variant per Ebola strain ----------
REPRESENTATIVES = {
    "early_control":     "Bundibugyo (CFR approx 30%)",
    "moderate_control":  "Sudan (CFR approx 50%)",
    "slow_control":      "Zaire typical (CFR approx 60%)",
    "high_transmission": "Zaire severe (CFR approx 70%)",
}

REP     = 16
ORIGIN  = 80
HORIZON = 7

# ---------- Build the 2x2 figure ----------
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle(
    f"Inferred vs true latent infectious stock $I(t)$ across Ebola strains "
    f"(rep {REP}, origin {ORIGIN}, horizon {HORIZON})",
    fontsize=13, fontweight="bold",
)

for ax, (variant, label) in zip(axes.flat, REPRESENTATIVES.items()):
    # --- load both truth and observations ---
    cfg = make_config(variant, rep_for_params=REP)
    truth_df, obs_df = load_truth_obs(variant, REP)
    df_full = prepare(obs_df, cfg)
    scale   = float(df_full["scale_factor"].iloc[0])

    # --- train model and forecast ---
    history_df = df_full.iloc[:ORIGIN].copy()
    future_df  = df_full.iloc[ORIGIN:ORIGIN + HORIZON].copy()
    history    = to_tensors(history_df, cfg)

    model = EbolaHybrid(cfg, history_df).to(DEVICE)
    train(model, history, cfg, verbose=False)

    future = to_tensors(future_df, cfg)
    fc = mc_forecast(model, history, future["t"], HORIZON, cfg)

    # --- extract inferred I(t) (model output is scaled; un-scale it) ---
    I_samples = fc["I_samples"].cpu().numpy()          # [M, HORIZON]
    I_median  = np.median(I_samples, axis=0) / scale
    I_lo      = np.quantile(I_samples, 0.05, axis=0) / scale
    I_hi      = np.quantile(I_samples, 0.95, axis=0) / scale

    # --- extract TRUE I(t) and TRUE new exposures from truth.csv ---
    # truth.csv is already on the ORIGINAL case scale, so no scaling needed.
    if "I_true" not in truth_df.columns:
        raise KeyError(
            f"truth.csv for {variant} rep {REP} has no 'I_true' column. "
            f"Columns present: {list(truth_df.columns)}"
        )
    if "new_exposures_true" not in truth_df.columns:
        raise KeyError(
            f"truth.csv for {variant} rep {REP} has no 'new_exposures_true' column. "
            f"Columns present: {list(truth_df.columns)}"
        )
    true_I_full       = truth_df["I_true"].values             # original scale
    true_E_onset_full = truth_df["new_exposures_true"].values # original scale
    true_I_future       = true_I_full[ORIGIN:ORIGIN + HORIZON]
    true_E_onset_future = true_E_onset_full[ORIGIN:ORIGIN + HORIZON]

    # --- observed daily cases: divide by scale to put on the ORIGINAL axis ---
    y_obs_future = future["Y"].cpu().numpy() / scale

    days = np.arange(1, HORIZON + 1)

    # --- plot the four series ---
    ax.plot(days, true_I_future, "-", color="blue", lw=2.0,
            label="True $I(t)$ (simulated)")
    ax.plot(days, I_median, "--", color="green", lw=2.0,
            label="Inferred $I(t)$ (median)")
    ax.fill_between(days, I_lo, I_hi, color="green", alpha=0.18,
                    label="90% CI (inferred)")
    ax.plot(days, true_E_onset_future, ":", color="orange", lw=1.6,
            label="True new exposures (drives cases)")
    ax.plot(days, y_obs_future, "o-", color="black", lw=1.4, ms=4,
            label="Observed $Y_t$")

    # --- annotate relative error between inferred and true median ---
    rel_err = np.abs(I_median - true_I_future) / np.maximum(true_I_future, 1e-6)
    mean_rel_err = float(np.mean(rel_err))
    ax.text(
        0.98, 0.02,
        f"mean |rel. error| = {mean_rel_err*100:.1f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="gray"),
    )

    ax.set_xlabel("Forecast day")
    ax.set_ylabel("Cases / infectious stock (original scale)")
    ax.set_title(label)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

plt.tight_layout()
out = Path("figures") / "fig_4_2_latent_vs_truth.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"[out] {out}")