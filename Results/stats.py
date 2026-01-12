import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

# ---- Load the combined results ----
df = pd.read_csv("results_summary.csv")

# ---- Prepare comparison ----
# Pivot so each algorithm’s results line up per dataset
pivot_acc = df.pivot(index="Dataset", columns="Algorithm", values="Accuracy")
pivot_fit = df.pivot(index="Dataset", columns="Algorithm", values="Final Best Fitness")

target_algo = "BQIHPFA"
algos = [a for a in pivot_acc.columns if a != target_algo]

results = []

# ---- Statistical comparison ----
for algo in algos:
    acc_t, acc_p = ttest_rel(pivot_acc[target_algo], pivot_acc[algo])
    fit_t, fit_p = ttest_rel(pivot_fit[target_algo], pivot_fit[algo])

    try:
        acc_w, acc_wp = wilcoxon(pivot_acc[target_algo], pivot_acc[algo])
        fit_w, fit_wp = wilcoxon(pivot_fit[target_algo], pivot_fit[algo])
    except ValueError:
        acc_w, acc_wp, fit_w, fit_wp = (None, None, None, None)

    results.append({
        "Comparison": f"{target_algo} vs {algo}",
        "t-test Acc (p)": round(acc_p, 5),
        "Wilcoxon Acc (p)": round(acc_wp, 5) if acc_wp is not None else "N/A",
        "t-test Fit (p)": round(fit_p, 5),
        "Wilcoxon Fit (p)": round(fit_wp, 5) if fit_wp is not None else "N/A"
    })

# ---- Save results ----
res_df = pd.DataFrame(results)
res_df.to_csv("statistical_significance.csv", index=False)

print("\n✅ Statistical comparison completed.")
print(res_df)
print("\nInterpretation:")
print("- p < 0.05 → statistically significant difference.")
print("- Lower p-values mean stronger evidence that BQIHPFA performs differently.")
