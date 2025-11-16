import pandas as pd
import numpy as np
import networkx as nx
import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt

print("="*80)
print("CLUSTERING COEFFICIENT ANALYSIS")
print("="*80)

# Define thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Create comparison_plots folder
os.makedirs('comparison_plots', exist_ok=True)

# Checkpoint setup
checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = f'{checkpoint_dir}/clustering_checkpoint.pkl'

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    print("\n✓ Found checkpoint file. Loading previous progress...")
    with open(checkpoint_file, 'rb') as f:
        results = pickle.load(f)
    print(f"  Loaded results for {len(results)} thresholds")
else:
    results = {}

print("\nComputing clustering coefficients for all thresholds...")

global_clustering_data = []

for theta in thresholds:
    theta_str = f"{theta:.2f}"
    
    # Skip if already computed
    if theta_str in results:
        print(f"\n✓ θ = {theta_str} already computed (from checkpoint)")
        # Extract global clustering from saved data
        clustering_df = results[theta_str]
        global_cc = clustering_df['clustering_coefficient'].mean()
        global_clustering_data.append({
            'theta': theta,
            'global_clustering': global_cc
        })
        continue
    
    print(f"\n{'='*60}")
    print(f"Processing θ = {theta_str}")
    print(f"{'='*60}")
    
    folder = f"theta_{theta_str}"
    
    # Load adjacency matrix
    adj_df = pd.read_csv(f'{folder}/adjacency_matrix.csv', index_col=0)
    
    # Create graph
    G = nx.from_pandas_adjacency(adj_df)
    
    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Compute clustering coefficient for each node
    print("  Computing clustering coefficients...")
    clustering = nx.clustering(G, weight='weight')
    
    # Create DataFrame
    clustering_data = {
        'Symbol': list(clustering.keys()),
        'clustering_coefficient': list(clustering.values())
    }
    clustering_df = pd.DataFrame(clustering_data)
    
    # Add company info
    node_info = pd.read_csv(f'{folder}/node_list.csv')
    clustering_df = clustering_df.merge(node_info[['Symbol', 'Company_Name', 'Industry']], 
                                        on='Symbol', how='left')
    
    # Reorder columns
    cols = ['Symbol', 'Company_Name', 'Industry', 'clustering_coefficient']
    clustering_df = clustering_df[cols]
    
    # Save to theta folder
    clustering_df.to_csv(f'{folder}/clustering_coefficients.csv', index=False)
    print(f"  ✓ Saved to {folder}/clustering_coefficients.csv")
    
    # Calculate global clustering coefficient
    global_cc = clustering_df['clustering_coefficient'].mean()
    print(f"  Global clustering coefficient: {global_cc:.4f}")
    
    global_clustering_data.append({
        'theta': theta,
        'global_clustering': global_cc
    })
    
    # Store in results
    results[theta_str] = clustering_df
    
    # Save checkpoint
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print("  ✓ Checkpoint saved")

print("\n" + "="*80)
print("CREATING COMPARISON VISUALIZATIONS")
print("="*80)

# Plot: Global clustering coefficient vs threshold
global_clustering_df = pd.DataFrame(global_clustering_data)

plt.figure(figsize=(10, 6))
plt.plot(global_clustering_df['theta'], 
         global_clustering_df['global_clustering'], 
         'o-', linewidth=2.5, markersize=10, color='darkblue')
plt.xlabel('Threshold (θ)', fontsize=13)
plt.ylabel('Global Clustering Coefficient', fontsize=13)
plt.title('Global Clustering Coefficient vs Threshold', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('comparison_plots/clustering_vs_theta.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: comparison_plots/clustering_vs_theta.png")
plt.close()

# Summary statistics
#print("\n" + "="*80")
print("SUMMARY STATISTICS")
print("="*80)

summary_stats = []
for theta_str in [f"{t:.2f}" for t in thresholds]:
    df = results[theta_str]
    stats = {
        'Theta': theta_str,
        'Global_Clustering': df['clustering_coefficient'].mean(),
        'Min_Clustering': df['clustering_coefficient'].min(),
        'Max_Clustering': df['clustering_coefficient'].max(),
        'Std_Clustering': df['clustering_coefficient'].std(),
        'Nodes_with_Zero_Clustering': (df['clustering_coefficient'] == 0).sum(),
    }
    summary_stats.append(stats)

summary_df = pd.DataFrame(summary_stats)
summary_df.to_csv('comparison_plots/clustering_summary_statistics.csv', index=False)

print("\n" + summary_df.to_string(index=False))

# Additional plot: Distribution of clustering coefficients
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for idx, theta in enumerate(thresholds):
    theta_str = f"{theta:.2f}"
    df = results[theta_str]
    
    ax = axes[idx]
    ax.hist(df['clustering_coefficient'], bins=30, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Clustering Coefficient', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_title(f'θ = {theta_str}', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

# Remove the extra subplot
axes[-1].axis('off')

plt.tight_layout()
plt.savefig('comparison_plots/clustering_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_plots/clustering_distributions.png")
plt.close()

# Clean up checkpoint
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) == 0:
        os.rmdir(checkpoint_dir)
    print("\n✓ Checkpoint files cleaned up")

print("\n" + "="*80)
print("CLUSTERING ANALYSIS COMPLETE!")
print("="*80)
print("\nOutput files:")
print("  • theta_X.XX/clustering_coefficients.csv (for each threshold)")
print("  • comparison_plots/clustering_vs_theta.png")
print("  • comparison_plots/clustering_distributions.png")
print("  • comparison_plots/clustering_summary_statistics.csv")
print("="*80)