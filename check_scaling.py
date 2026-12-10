import pandas as pd
import glob
import os

VARIANTS = [
    "rapid_control", "slow_control", "high_transmission",
    "extreme_outbreak", "moderate_control", "early_control", "multiple_waves",
]

print(f'{"variant":<20s} {"hist_peak(1-80)":>16s} {"full_peak":>12s} {"scaled?":>8s}')
print("-" * 60)

for v in VARIANTS:
    f = f"synthetic_data_strains/synthetic_{v}/rep_16/observations.csv"
    if not os.path.exists(f):
        candidates = glob.glob(f"synthetic_data_strains/synthetic_{v}/rep_*/observations.csv")
        if not candidates:
            print(f"{v:<20s} (no observations.csv found)")
            continue
        f = candidates[0]
    df = pd.read_csv(f)
    hist_peak = float(df["reported_cases"].iloc[:80].max())
    full_peak = float(df["reported_cases"].max())
    scaled = "yes" if hist_peak > 100 else "no"
    print(f"{v:<20s} {hist_peak:>16.1f} {full_peak:>12.1f} {scaled:>8s}")