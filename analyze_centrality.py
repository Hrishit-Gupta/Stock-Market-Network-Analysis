import pandas as pd
import numpy as np
import networkx as nx
import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("CENTRALITY ANALYSIS ACROSS MULTIPLE THRESHOLDS")
print("="*80)

# Define thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Create comparison_plots folder
os.makedirs('comparison_plots', exist_ok=True)
os.makedirs('comparison_plots/centrality_vs_theta', exist_ok=True)

# Checkpoint setup
checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = f'{checkpoint_dir}/centrality_checkpoint.pkl'

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    print("\n✓ Found checkpoint file. Loading previous progress...")
    with open(checkpoint_file, 'rb') as f:
        results = pickle.load(f)
    print(f"  Loaded results for {len(results)} thresholds")
else:
    results = {}

print("\nComputing centrality measures for all thresholds...")

for theta in thresholds:
    theta_str = f"{theta:.2f}"
    
    # Skip if already computed
    if theta_str in results:
        print(f"\n✓ θ = {theta_str} already computed (from checkpoint)")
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
    
    # Initialize results dictionary for this theta
    centrality_data = {
        'Symbol': list(G.nodes())
    }
    
    # 1. Degree Centrality (weighted)
    print("  Computing degree centrality...")
    degree_cent = nx.degree_centrality(G)
    # For weighted version
    weighted_degree = dict(G.degree(weight='weight'))
    max_weighted_degree = max(weighted_degree.values()) if weighted_degree.values() else 1
    weighted_degree_cent = {node: val/max_weighted_degree for node, val in weighted_degree.items()}
    centrality_data['degree_centrality'] = [weighted_degree_cent[node] for node in centrality_data['Symbol']]
    
    # 2. Betweenness Centrality
    print("  Computing betweenness centrality...")
    betweenness_cent = nx.betweenness_centrality(G, weight='weight')
    centrality_data['betweenness_centrality'] = [betweenness_cent[node] for node in centrality_data['Symbol']]
    
    # 3. Harmonic Centrality (handles disconnected graphs)
    print("  Computing harmonic centrality...")
    harmonic_cent = nx.harmonic_centrality(G, distance='weight')
    centrality_data['harmonic_centrality'] = [harmonic_cent[node] for node in centrality_data['Symbol']]
    
    # 4. Eigenvector Centrality
    print("  Computing eigenvector centrality...")
    try:
        eigenvector_cent = nx.eigenvector_centrality(G, weight='weight', max_iter=1000)
        centrality_data['eigenvector_centrality'] = [eigenvector_cent[node] for node in centrality_data['Symbol']]
    except:
        # If eigenvector centrality fails (disconnected graph), use 0
        print("    Warning: Eigenvector centrality failed, using zeros")
        centrality_data['eigenvector_centrality'] = [0] * len(centrality_data['Symbol'])
    
    # Create DataFrame
    cent_df = pd.DataFrame(centrality_data)
    
    # Add company info
    node_info = pd.read_csv(f'{folder}/node_list.csv')
    cent_df = cent_df.merge(node_info[['Symbol', 'Company_Name', 'Industry']], 
                            on='Symbol', how='left')
    
    # Reorder columns
    cols = ['Symbol', 'Company_Name', 'Industry', 
            'degree_centrality', 'betweenness_centrality', 
            'harmonic_centrality', 'eigenvector_centrality']
    cent_df = cent_df[cols]
    
    # Save to theta folder
    cent_df.to_csv(f'{folder}/centrality_scores.csv', index=False)
    print(f"  ✓ Saved to {folder}/centrality_scores.csv")
    
    # Store in results
    results[theta_str] = cent_df
    
    # Save checkpoint
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print("  ✓ Checkpoint saved")

print("\n" + "="*80)
print("CREATING COMPARISON VISUALIZATIONS")
print("="*80)

# Combine all results for comparison
all_data = []
for theta_str, df in results.items():
    df_copy = df.copy()
    df_copy['theta'] = float(theta_str)
    all_data.append(df_copy)

combined_df = pd.concat(all_data, ignore_index=True)

# Summary statistics
print("\nGenerating summary statistics...")

summary_stats = []
for theta_str in [f"{t:.2f}" for t in thresholds]:
    df = results[theta_str]
    stats = {
        'Theta': theta_str,
        'Mean_Degree': df['degree_centrality'].mean(),
        'Max_Degree': df['degree_centrality'].max(),
        'Mean_Betweenness': df['betweenness_centrality'].mean(),
        'Max_Betweenness': df['betweenness_centrality'].max(),
        'Mean_Harmonic': df['harmonic_centrality'].mean(),
        'Max_Harmonic': df['harmonic_centrality'].max(),
        'Mean_Eigenvector': df['eigenvector_centrality'].mean(),
        'Max_Eigenvector': df['eigenvector_centrality'].max(),
    }
    summary_stats.append(stats)

summary_df = pd.DataFrame(summary_stats)
summary_df.to_csv('comparison_plots/centrality_summary_statistics.csv', index=False)

print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)
print(summary_df.to_string(index=False))

# Plot 1: Mean centrality values vs theta
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = ['degree_centrality', 'betweenness_centrality', 
           'harmonic_centrality', 'eigenvector_centrality']
titles = ['Degree Centrality', 'Betweenness Centrality', 
          'Harmonic Centrality', 'Eigenvector Centrality']

for ax, metric, title in zip(axes.flat, metrics, titles):
    mean_vals = [results[f"{t:.2f}"][metric].mean() for t in thresholds]
    max_vals = [results[f"{t:.2f}"][metric].max() for t in thresholds]
    
    ax.plot(thresholds, mean_vals, 'o-', linewidth=2, markersize=8, label='Mean')
    ax.plot(thresholds, max_vals, 's--', linewidth=2, markersize=8, label='Max')
    ax.set_xlabel('Threshold (θ)', fontsize=11)
    ax.set_ylabel(title, fontsize=11)
    ax.set_title(f'{title} vs Threshold', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig('comparison_plots/centrality_vs_theta/mean_max_centrality_trends.png', 
            dpi=300, bbox_inches='tight')
print("\n✓ Saved: comparison_plots/centrality_vs_theta/mean_max_centrality_trends.png")
plt.close()

# Plot 2: Top 10 stocks centrality heatmap for each metric
print("\nGenerating top stocks comparison plots...")

for metric, title in zip(metrics, titles):
    # Get top 10 stocks by this metric (averaged across all thetas)
    avg_centrality = combined_df.groupby('Symbol')[metric].mean().sort_values(ascending=False)
    top_stocks = avg_centrality.head(10).index.tolist()
    
    # Create heatmap data
    heatmap_data = []
    for stock in top_stocks:
        row = [results[f"{t:.2f}"][results[f"{t:.2f}"]['Symbol'] == stock][metric].values[0] 
               for t in thresholds]
        heatmap_data.append(row)
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.heatmap(heatmap_data, 
                xticklabels=[f"{t:.2f}" for t in thresholds],
                yticklabels=top_stocks,
                cmap='YlOrRd', annot=True, fmt='.3f', cbar_kws={'label': title})
    plt.xlabel('Threshold (θ)', fontsize=12)
    plt.ylabel('Stock Symbol', fontsize=12)
    plt.title(f'Top 10 Stocks by {title} Across Thresholds', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'comparison_plots/centrality_vs_theta/top10_{metric}_heatmap.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

print("  ✓ Saved top 10 heatmaps for all centrality measures")

# Clean up checkpoint
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    if len(os.listdir(checkpoint_dir)) == 0:
        os.rmdir(checkpoint_dir)
    print("\n✓ Checkpoint files cleaned up")

print("\n" + "="*80)
print("CENTRALITY ANALYSIS COMPLETE!")
print("="*80)
print("\nOutput files:")
print("  • theta_X.XX/centrality_scores.csv (for each threshold)")
print("  • comparison_plots/centrality_summary_statistics.csv")
print("  • comparison_plots/centrality_vs_theta/mean_max_centrality_trends.png")
print("  • comparison_plots/centrality_vs_theta/top10_*_heatmap.png (4 files)")
print("="*80)