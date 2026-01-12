import pandas as pd
import glob
import os

# ---- Locate CSV files ----
csv_files = glob.glob("*_Convergence_Speed_Table.csv")

if not csv_files:
    raise FileNotFoundError("No *_Convergence_Speed_Table.csv files found in this folder. "
                            "Please check filenames or folder path.")

all_tables = []

# ---- Read and label ----
for file in csv_files:
    dataset_name = os.path.basename(file).replace("_Convergence_Speed_Table.csv", "")
    df = pd.read_csv(file)
    
    # Check columns
    if "Algorithm" not in df.columns or "Final Best Fitness" not in df.columns:
        print(f"Skipping {file}: Missing required columns")
        continue
    
    df["Dataset"] = dataset_name
    # Compute accuracy (1 - fitness)
    df["Accuracy"] = 1 - df["Final Best Fitness"]
    
    all_tables.append(df[["Dataset", "Algorithm", "Accuracy", "Final Best Fitness"]])

# ---- Combine all ----
if not all_tables:
    raise ValueError("No valid CSV tables were found or parsed successfully.")

combined = pd.concat(all_tables, ignore_index=True)

# ---- Save ----
combined.to_csv("results_summary.csv", index=False)
print("✅ Combined results saved to 'results_summary.csv'")
print(combined)
