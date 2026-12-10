import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXACT = [
    "Brute force",
    "Back tracking",
    "Divide and conquer",
    "Dynamic programming (2D)",
    "Dynamic programming (1D)",
]
LEVELS = ["easy", "medium", "hard"]

df = pd.read_csv("results.csv")
df["gap_pct"] = pd.to_numeric(df["gap_pct"], errors="coerce")


def cell(group):
    statuses = set(group["status"])
    if "TIMEOUT" in statuses:
        return "TIMEOUT"
    if "MEMOUT" in statuses:
        return "MEMOUT"
    if "ERROR" in statuses:
        return "ERROR"
    t = group["time_s"]
    return f"{t.mean():.4g} [{t.min():.4g}, {t.max():.4g}]"


# 1. Tables: mean [min, max] runtime per algorithm and n
for level in LEVELS:
    sub = df[df["level"] == level]
    if sub.empty:
        continue
    sizes = sorted(sub["n"].unique())
    table = pd.DataFrame(index=sub["algorithm"].unique(), columns=sizes)
    for (algo, n), group in sub.groupby(["algorithm", "n"]):
        table.loc[algo, n] = cell(group)
    table = table.fillna("-")
    print(f"\nTABLE ({level}): mean [min, max] time in seconds")
    print(table.to_string())
    table.to_csv(f"table_{level}.csv")

# 2a. Plots: runtime vs n per level (log y)
for level in LEVELS:
    sub = df[(df["level"] == level) & (df["status"] == "OK")]
    if sub.empty:
        continue
    plt.figure()
    for algo in sub["algorithm"].unique():
        mean = sub[sub["algorithm"] == algo].groupby("n")["time_s"].mean()
        plt.plot(mean.index, mean.values, marker="o", label=algo)
    plt.yscale("log")
    plt.xlabel("n")
    plt.ylabel("mean time (s)")
    plt.title(f"Runtime vs n ({level})")
    plt.legend()
    plt.savefig(f"time_{level}.png")
    plt.close()

# 2b. Plot: DP runtime vs W at fixed n
if os.path.exists("dp_vs_w.csv"):
    dp = pd.read_csv("dp_vs_w.csv")
    dp = dp[dp["status"] == "OK"]
    if len(dp) >= 2:
        plt.figure()
        plt.loglog(dp["W"], dp["time_s"], marker="o")
        plt.xlabel("W")
        plt.ylabel("time (s)")
        plt.title(f"DP (1D) runtime vs W (n = {dp['n'].iloc[0]})")
        plt.savefig("dp_vs_w.png")
        plt.close()
        slope = np.polyfit(np.log(dp["W"]), np.log(dp["time_s"]), 1)[0]
        print(f"\nDP log-log slope of time vs W: {slope:.2f} (theory: 1)")

# 2c. Plots: greedy optimality gap vs n per level
greedy_df = df[df["algorithm"].str.startswith("Greedy") & df["gap_pct"].notna()]
for level in LEVELS:
    sub = greedy_df[greedy_df["level"] == level]
    if sub.empty:
        continue
    plt.figure()
    for algo in sub["algorithm"].unique():
        mean = sub[sub["algorithm"] == algo].groupby("n")["gap_pct"].mean()
        plt.plot(mean.index, mean.values, marker="o", label=algo)
    plt.xlabel("n")
    plt.ylabel("mean gap (%)")
    plt.title(f"Greedy optimality gap ({level})")
    plt.legend()
    plt.savefig(f"gap_{level}.png")
    plt.close()

# Greedy vs greedy (best single): does the variant change the results?
g1 = df[df["algorithm"] == "Greedy"][["level", "n", "seed", "best_value"]]
g2 = df[df["algorithm"] == "Greedy (best single)"][["level", "n", "seed", "best_value"]]
merged = g1.merge(g2, on=["level", "n", "seed"], suffixes=("_greedy", "_best_single"))
changed = merged[merged["best_value_greedy"] != merged["best_value_best_single"]]
print(f"\nGreedy (best single) changed the result on {len(changed)} of {len(merged)} instances")
if not changed.empty:
    print(changed.to_string(index=False))

# 3. Largest n solved (all seeds OK) per exact algorithm and level
print("\nLARGEST n SOLVED (all seeds OK)")
largest = pd.DataFrame(index=EXACT, columns=LEVELS)
for algo in EXACT:
    for level in LEVELS:
        sub = df[(df["algorithm"] == algo) & (df["level"] == level)]
        solved = [n for n, g in sub.groupby("n") if (g["status"] == "OK").all()]
        largest.loc[algo, level] = max(solved) if solved else "none"
print(largest.to_string())
largest.to_csv("largest_n.csv")

# 4. Verification table (easy level): all exact algorithms must agree
easy = df[(df["level"] == "easy") & (df["algorithm"].isin(EXACT))]
if not easy.empty:
    verification = easy.pivot_table(index=["n", "seed"], columns="algorithm",
                                    values="best_value", aggfunc="first")
    verification["match"] = verification.nunique(axis=1) == 1
    print("\nVERIFICATION (easy level)")
    print(verification.to_string())
    print("Mismatches:", int((~verification["match"]).sum()))
    verification.to_csv("verification.csv")

# DP memory: 1D vs 2D
dp_mem = df[df["algorithm"].str.startswith("Dynamic") & (df["status"] == "OK")]
if not dp_mem.empty:
    memory = dp_mem.pivot_table(index=["level", "n"], columns="algorithm",
                                values="peak_mem_mb", aggfunc="mean")
    print("\nDP PEAK MEMORY (MB, mean)")
    print(memory.to_string())

# 6.9 Predicted vs measured: fit time ~ c * 2^(slope * n)
print("\nEMPIRICAL GROWTH: log2(time) vs n (theory: slope 1 for brute/backtracking, 0.5 for dnc)")
for algo in ["Brute force", "Back tracking", "Divide and conquer"]:
    for level in LEVELS:
        sub = df[(df["algorithm"] == algo) & (df["level"] == level) & (df["status"] == "OK")]
        mean = sub.groupby("n")["time_s"].mean()
        mean = mean[mean > 0.05]  # ignore tiny times (process start-up noise)
        if len(mean) >= 3:
            slope, intercept = np.polyfit(mean.index, np.log2(mean.values), 1)
            print(f"{algo} ({level}): time ~ {2 ** intercept:.3g} * 2^({slope:.2f} * n)")
