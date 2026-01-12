"""
LOG Data Extractor for Multiple Datasets
Handles: Libras_ALGO_LOG.csv, Parkinsons_ALGO_LOG.csv, Sonar_ALGO_LOG.csv
Creates separate Excel files for each dataset + overall results
"""

import pandas as pd
import numpy as np
import os
from glob import glob

def extract_convergence_by_dataset():
    """
    Extract convergence data FOR EACH DATASET separately
    Creates 3 files: Convergence_Libras.csv, Convergence_Parkinsons.csv, Convergence_Sonar.csv
    """
    
    print("\n" + "=" * 80)
    print("LOG DATA EXTRACTOR FOR MULTIPLE DATASETS")
    print("=" * 80)
    
    # Find all LOG files
    log_files = glob("*_LOG.csv")
    
    if not log_files:
        print("\n❌ ERROR: No LOG files found!")
        print("Looking for files matching: *_LOG.csv")
        print("Expected format: Libras_BQIHPFA_LOG.csv, Parkinsons_BPSO_LOG.csv, etc.")
        return
    
    print(f"\n🔍 Found {len(log_files)} LOG files:\n")
    for f in sorted(log_files):
        print(f"   - {f}")
    
    # Group by dataset
    datasets = {}
    for filepath in log_files:
        # Parse filename: Libras_BQIHPFA_LOG.csv
        parts = filepath.replace("_LOG.csv", "").split("_")
        
        if len(parts) >= 2:
            dataset_name = parts[0]  # Libras, Parkinsons, Sonar
            algo_name = "_".join(parts[1:]) if len(parts) > 1 else "Unknown"
            
            if dataset_name not in datasets:
                datasets[dataset_name] = {}
            
            datasets[dataset_name][algo_name] = filepath
    
    print(f"\n📊 Organized by dataset:")
    for dataset, algos in sorted(datasets.items()):
        print(f"\n   {dataset}: {list(algos.keys())}")
    
    # Process each dataset
    for dataset_name, algo_files in sorted(datasets.items()):
        print(f"\n\n{'='*80}")
        print(f"PROCESSING: {dataset_name}")
        print(f"{'='*80}")
        
        all_data = {}
        
        for algo_name, filepath in sorted(algo_files.items()):
            print(f"\n  [{algo_name}] Processing {filepath}...")
            
            try:
                # Load and clean
                df = pd.read_csv(filepath)
                
                if 'eval' not in df.columns or 'best' not in df.columns:
                    print(f"     ⚠️  Missing 'eval' or 'best' columns")
                    continue
                
                df_clean = df[['eval', 'best']].copy()
                
                # Remove inf
                df_clean['best'] = pd.to_numeric(df_clean['best'], errors='coerce')
                df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna(subset=['best', 'eval'])
                df_clean = df_clean.sort_values('eval').reset_index(drop=True)
                
                if len(df_clean) == 0:
                    print(f"     ⚠️  No valid data after cleaning")
                    continue
                
                # Calculate best-so-far
                df_clean['best_so_far'] = df_clean['best'].cummin()
                
                # Smooth
                df_clean['best_so_far_smooth'] = df_clean['best_so_far'].rolling(
                    window=5, 
                    min_periods=1
                ).mean()
                
                result = df_clean[['eval', 'best_so_far_smooth']].copy()
                result.columns = ['Evaluation', f'{algo_name}_Best_So_Far']
                
                all_data[algo_name] = result
                
                inf_removed = len(df) - len(df_clean)
                print(f"     ✅ Cleaned! ({inf_removed} inf values removed)")
                print(f"        Starting: {df_clean['best_so_far'].iloc[0]:.6f}")
                print(f"        Final:    {df_clean['best_so_far'].iloc[-1]:.6f}")
                print(f"        Evals:    {int(df_clean['eval'].iloc[-1])}")
                
            except Exception as e:
                print(f"     ❌ Error: {e}")
                continue
        
        # Merge all algorithms for this dataset
        if all_data:
            print(f"\n  📊 Merging {len(all_data)} algorithms...")
            
            first_algo = list(all_data.keys())[0]
            merged_df = all_data[first_algo].copy()
            
            for algo in list(all_data.keys())[1:]:
                merged_df = merged_df.merge(
                    all_data[algo],
                    on='Evaluation',
                    how='outer'
                )
            
            merged_df = merged_df.sort_values('Evaluation').reset_index(drop=True)
            
            # Save
            output_file = f"Convergence_{dataset_name}.csv"
            merged_df.to_csv(output_file, index=False)
            
            print(f"  ✅ Saved: {output_file} ({len(merged_df)} rows, {len(all_data)} algorithms)")
            print(f"\n  📋 Preview:")
            print(f"     Columns: {list(merged_df.columns)}")
            print(f"     Rows: {len(merged_df)}")


def extract_experimental_results():
    """
    Extract final metrics from all files
    Creates: Experimental_Results_Summary.csv
    """
    
    print(f"\n\n{'='*80}")
    print("EXPERIMENTAL RESULTS EXTRACTION")
    print(f"{'='*80}\n")
    
    log_files = glob("*_LOG.csv")
    
    if not log_files:
        print("❌ No LOG files found!")
        return
    
    results = []
    
    for filepath in sorted(log_files):
        # Parse filename
        parts = filepath.replace("_LOG.csv", "").split("_")
        dataset_name = parts[0]
        algo_name = "_".join(parts[1:]) if len(parts) > 1 else "Unknown"
        
        print(f"Processing {dataset_name} + {algo_name}...", end=" ")
        
        try:
            df = pd.read_csv(filepath)
            
            if 'eval' not in df.columns or 'best' not in df.columns or 'sel' not in df.columns or 'ts_ms' not in df.columns:
                print("⚠️  Missing columns")
                continue
            
            df_clean = df[['eval', 'best', 'sel', 'ts_ms']].copy()
            df_clean['best'] = pd.to_numeric(df_clean['best'], errors='coerce')
            df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna()
            
            if len(df_clean) == 0:
                print("⚠️  No valid data")
                continue
            
            final_row = df_clean.iloc[-1]
            
            # Get total features from dataset
            total_features = {
                'Libras': 90,
                'Parkinsons': 22,
                'Sonar': 60
            }
            total_feat = total_features.get(dataset_name, 15)
            
            final_fitness = float(final_row['best'])
            accuracy = (1.0 - final_fitness) * 100
            features_selected = int(final_row['sel'])
            runtime_seconds = float(final_row['ts_ms']) / 1000
            total_evaluations = int(final_row['eval'])
            feature_reduction = (1 - features_selected / total_feat) * 100
            
            results.append({
                'Dataset': dataset_name,
                'Algorithm': algo_name,
                'Final Fitness': round(final_fitness, 6),
                'Accuracy (%)': round(accuracy, 2),
                'Features Selected': features_selected,
                'Total Features': total_feat,
                'Feature Reduction (%)': round(feature_reduction, 2),
                'Runtime (seconds)': round(runtime_seconds, 3),
                'Total Evaluations': total_evaluations
            })
            
            print(f"✅ ({accuracy:.1f}% acc, {feature_reduction:.0f}% reduction)")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            continue
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        output_file = "Experimental_Results_Summary.csv"
        results_df.to_csv(output_file, index=False)
        
        print(f"\n✅ Saved: {output_file}")
        print(f"\n📊 Summary by Dataset:\n")
        
        # Show by dataset
        for dataset in sorted(results_df['Dataset'].unique()):
            print(f"\n{dataset}:")
            subset = results_df[results_df['Dataset'] == dataset]
            print(subset[['Algorithm', 'Accuracy (%)', 'Feature Reduction (%)', 'Runtime (seconds)']].to_string(index=False))


def main():
    print("\n🔧 LOG DATA EXTRACTOR FOR MULTI-DATASET PROJECTS\n")
    
    # Check for LOG files
    log_files = glob("*_LOG.csv")
    if not log_files:
        print("❌ ERROR: No LOG files found in current directory!")
        print("\nExpected file format:")
        print("  - Libras_BQIHPFA_LOG.csv")
        print("  - Libras_BPSO_LOG.csv")
        print("  - Libras_BGWO_LOG.csv")
        print("  - Libras_BWO_LOG.csv")
        print("  - Parkinsons_BQIHPFA_LOG.csv")
        print("  - ... (and so on)")
        return
    
    # Extract
    extract_convergence_by_dataset()
    extract_experimental_results()
    
    print(f"\n\n{'='*80}")
    print("✅ EXTRACTION COMPLETE!")
    print(f"{'='*80}\n")
    print("📁 Generated files:\n")
    
    generated = glob("Convergence_*.csv") + glob("Experimental_*.csv")
    for f in sorted(generated):
        size = os.path.getsize(f)
        print(f"   ✅ {f} ({size:,} bytes)")
    
    print(f"""
📊 TO CREATE CHARTS IN EXCEL:

1️⃣  CONVERGENCE CHARTS (Line Charts):
   - Open: Convergence_Libras.csv
   - Select all data
   - Insert → Chart → XY Scatter with Smooth Lines
   - Title: "Convergence Speed - LIBRAS Movement"
   
   - Repeat for: Convergence_Parkinsons.csv, Convergence_Sonar.csv

2️⃣  EXPERIMENTAL RESULTS (Grouped Column Chart):
   - Open: Experimental_Results_Summary.csv
   - Filter by dataset (e.g., only Libras rows)
   - Select columns: Algorithm, Accuracy (%), Feature Reduction (%), Runtime
   - Insert → Chart → Clustered Column
   - Title: "Algorithm Performance - LIBRAS"

3️⃣  SUMMARY TABLE (Already in CSV):
   - Use Experimental_Results_Summary.csv directly in your paper
   - Shows all metrics across all datasets and algorithms

Done! 🎉
""")


if __name__ == "__main__":
    main()
    input("\nPress Enter to exit...")
