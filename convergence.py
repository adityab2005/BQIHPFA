import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---- Config ----
files = {
    "BQIHPFA": "BQIHPFA_LOG.csv",
    "BPSO": "BPSO_LOG.csv",
    "BGWO": "BGWO_LOG.csv",
    "BWO": "BWO_LOG.csv"
}
output_plot = "Convergence_Speed.png"
output_table = "Convergence_Speed_Table.csv"

# ---- Storage ----
summary = []

plt.figure(figsize=(10, 6))

for algo, file in files.items():
    try:
        df = pd.read_csv(file)
        if "eval" not in df.columns or "best" not in df.columns:
            print(f"Skipping {algo}: missing required columns")
            continue

        # Clean data
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["best", "eval"])
        df = df.sort_values("eval")
        df["best_so_far"] = df["best"].cummin()

        # Compute convergence metrics
        initial_fitness = float(df["best_so_far"].iloc[0])
        final_fitness = float(df["best_so_far"].iloc[-1])

        # Avoid division by zero or NaN
        if np.isinf(initial_fitness) or np.isinf(final_fitness) or np.isnan(final_fitness):
            print(f"Warning: {algo} has invalid fitness values; skipping convergence rate.")
            convergence_rate = np.nan
        else:
            convergence_rate = (initial_fitness - final_fitness) / max(df["eval"].iloc[-1], 1)

        # 95% threshold computation
        threshold = initial_fitness - 0.95 * (initial_fitness - final_fitness)
        near_idx = np.argmax(df["best_so_far"] <= threshold)
        eval_to_95 = df["eval"].iloc[near_idx] if near_idx > 0 else df["eval"].iloc[-1]

        # Early mean (first 10%)
        early_cut = max(1, int(0.1 * len(df)))
        early_mean = df["best_so_far"].iloc[:early_cut].replace([np.inf, -np.inf], np.nan).mean()
        if np.isnan(early_mean):
            early_mean = df["best_so_far"].iloc[0]

        # Last improvement detection
        diffs = df["best_so_far"].diff()
        improve_idxs = np.where(diffs < 0)[0]
        last_improve_eval = int(df["eval"].iloc[improve_idxs[-1]]) if len(improve_idxs) > 0 else int(df["eval"].iloc[-1])

        # Append summary
        summary.append({
            "Algorithm": algo,
            "Final Best Fitness": round(final_fitness, 5),
            "Evals to 95% Best": int(eval_to_95),
            "Early Mean Fitness": round(early_mean, 5),
            "Last Improve Eval": int(last_improve_eval),
            "Convergence Rate": (
                round(convergence_rate, 8) if not np.isnan(convergence_rate) else "N/A"
            )
        })

        # Smooth curve using moving average
        smooth_y = df["best_so_far"].rolling(window=5, min_periods=1).mean()
        plt.plot(df["eval"], smooth_y, label=algo, linewidth=1.8)

    except Exception as e:
        print(f"Error processing {file}: {e}")

# ---- Plot ----
plt.title("Convergence Graph Parkinson's Disease", fontsize=14)
plt.xlabel("Function Evaluations", fontsize=12)
plt.ylabel("Best-So-Far Fitness", fontsize=12)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(output_plot, dpi=300)
plt.show()

# ---- Table ----
summary_df = pd.DataFrame(summary)
summary_df.to_csv(output_table, index=False)
print("\nConvergence Speed Summary:")
print(summary_df)
print(f"\nSaved plot to {output_plot} and table to {output_table}")
