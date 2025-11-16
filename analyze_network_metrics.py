import pandas as pd
import numpy as np
import networkx as nx
import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt

print("="*80)
print("NETWORK METRICS ANALYSIS")
print("="*80)

# Define thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Create comparison_plots folder
os.makedirs('comparison_plots', exist_ok=True)

# Checkpoint setup
checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = f'{checkpoint_dir}/network_metrics_checkpoint.pkl'

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    print("\n✓ Found checkpoint file. Loading previous progress...")
    with open(checkpoint_file, 'rb') as f:
        results = pickle.load(f)
    print(f"  Loaded results for {len(results)} thresholds")
else:
    results = {}

print("\nComputing network metrics for all thresholds...")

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
    
    # Initialize metrics dictionary
    metrics = {
        'theta': theta,
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
    }
    
    # 1. Network Density
    print("  Computing density...")
    metrics['density'] = nx.density(G)
    
    # 2. Check connectivity
    is_connected = nx.is_connected(G)
    metrics['is_connected'] = is_connected
    
    if is_connected:
        print("  Network is connected")
        # 3. Average shortest path length
        print("  Computing average path length...")
        metrics['avg_path_length'] = nx.average_shortest_path_length(G, weight='weight')
        
        # 4. Diameter
        print("  Computing diameter...")
        metrics['diameter'] = nx.diameter(G, weight='weight')
        
        # 5. Radius
        metrics['radius'] = nx.radius(G, weight='weight')
        
        # All nodes in largest component
        metrics['largest_component_size'] = G.number_of_nodes()
        metrics['largest_component_fraction'] = 1.0
        
    else:
        print("  Network is disconnected")
        # Get largest connected component
        largest_cc = max(nx.connected_components(G), key=len)
        G_largest = G.subgraph(largest_cc).copy()
        
        metrics['largest_component_size'] = len(largest_cc)
        metrics['largest_component_fraction'] = len(largest_cc) / G.number_of_nodes()
        
        # Compute metrics on largest component
        print(f"  Computing metrics on largest component ({len(largest_cc)} nodes)...")
        metrics['avg_path_length'] = nx.average_shortest_path_length(G_largest, weight='weight')
        metrics['diameter'] = nx.diameter(G_largest, weight='weight')
        metrics['radius'] = nx.radius(G_largest, weight='weight')
    
    # 6. Transitivity (global clustering coefficient)
    print("  Computing transitivity...")
    metrics['transitivity'] = nx.transitivity(G)
    
    # 7. Number of connected components
    metrics['num_components'] = nx.number_connected_components(G)
    
    # 8. Average degree
    degrees = [d for n, d in G.degree()]
    metrics['avg_degree'] = np.mean(degrees)
    
    # Print summary
    print(f"\n  Summary:")
    print(f"    Density: {metrics['density']:.4f}")
    print(f"    Avg Path Length: {metrics['avg_path_length']:.4f}")
    print(f"    Diameter: {metrics['diameter']:.4f}")
    print(f"    Transitivity: {metrics['transitivity']:.4f}")
    print(f"    Components: {metrics['num_components']}")
    
    # Store results
    results[theta_str] = metrics
    
    # Save checkpoint
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print("  ✓ Checkpoint saved")

print("\n" + "="*80)
print("CREATING NETWORK METRICS VISUALIZATIONS")
print("="*80)

# Create DataFrame
metrics_df = pd.DataFrame([results[f"{t:.2f}"] for t in thresholds])

# Plot 1: Multiple metrics vs threshold
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Density
ax1 = axes[0, 0]
ax1.plot(metrics_df['theta'], metrics_df['density'], 'o-', linewidth=2.5, markersize=10, color='blue')
ax1.set_xlabel('Threshold (θ)', fontsize=11)
ax1.set_ylabel('Network Density', fontsize=11)
ax1.set_title('Network Density vs Threshold', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

# Average Path Length
ax2 = axes[0, 1]
ax2.plot(metrics_df['theta'], metrics_df['avg_path_length'], 'o-', linewidth=2.5, markersize=10, color='green')
ax2.set_xlabel('Threshold (θ)', fontsize=11)
ax2.set_ylabel('Average Path Length', fontsize=11)
ax2.set_title('Average Path Length vs Threshold', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# Diameter
ax3 = axes[0, 2]
ax3.plot(metrics_df['theta'], metrics_df['diameter'], 'o-', linewidth=2.5, markersize=10, color='red')
ax3.set_xlabel('Threshold (θ)', fontsize=11)
ax3.set_ylabel('Diameter', fontsize=11)
ax3.set_title('Network Diameter vs Threshold', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)

# Transitivity
ax4 = axes[1, 0]
ax4.plot(metrics_df['theta'], metrics_df['transitivity'], 'o-', linewidth=2.5, markersize=10, color='purple')
ax4.set_xlabel('Threshold (θ)', fontsize=11)
ax4.set_ylabel('Transitivity', fontsize=11)
ax4.set_title('Transitivity vs Threshold', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)

# Number of components
ax5 = axes[1, 1]
ax5.plot(metrics_df['theta'], metrics_df['num_components'], 'o-', linewidth=2.5, markersize=10, color='orange')
ax5.set_xlabel('Threshold (θ)', fontsize=11)
ax5.set_ylabel('Number of Components', fontsize=11)
ax5.set_title('Connected Components vs Threshold', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3)

# Largest component fraction
ax6 = axes[1, 2]
ax6.plot(metrics_df['theta'], metrics_df['largest_component_fraction'], 'o-', linewidth=2.5, markersize=10, color='brown')
ax6.set_xlabel('Threshold (θ)', fontsize=11)
ax6.set_ylabel('Fraction of Nodes', fontsize=11)
ax6.set_title('Largest Component Fraction vs Threshold', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_plots/network_metrics_vs_theta.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: comparison_plots/network_metrics_vs_theta.png")
plt.close()

# Summary statistics table
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

summary_cols = ['theta', 'num_nodes', 'num_edges', 'density', 'avg_path_length', 
                'diameter', 'transitivity', 'num_components', 'largest_component_fraction']
summary_df = metrics_df[summary_cols].copy()
summary_df['theta'] = summary_df['theta'].apply(lambda x: f"{x:.2f}")
summary_df.columns = ['Theta', 'Nodes', 'Edges', 'Density', 'Avg_Path_Length', 
                       'Diameter', 'Transitivity', 'Components', 'Largest_CC_Fraction']

print("\n" + summary_df.to_string(index=False))

# Save to CSV
summary_df.to_csv('comparison_plots/network_metrics_statistics.csv', index=False)
print("\n✓ Saved: comparison_plots/network_metrics_statistics.csv")

# Additional plot: Comparison of key metrics on same plot
fig, ax = plt.subplots(figsize=(12, 6))

# Normalize metrics to 0-1 scale for comparison
normalized_density = (metrics_df['density'] - metrics_df['density'].min()) / (metrics_df['density'].max() - metrics_df['density'].min())
normalized_transitivity = (metrics_df['transitivity'] - metrics_df['transitivity'].min()) / (metrics_df['transitivity'].max() - metrics_df['transitivity'].min())
normalized_path = (metrics_df['avg_path_length'] - metrics_df['avg_path_length'].min()) / (metrics_df['avg_path_length'].max() - metrics_df['avg_path_length'].min())

ax.plot(metrics_df['theta'], normalized_density, 'o-', linewidth=2.5, markersize=8, label='Density (normalized)')
ax.plot(metrics_df['theta'], normalized_transitivity, 's-', linewidth=2.5, markersize=8, label='Transitivity (normalized)')
ax.plot(metrics_df['theta'], normalized_path, '^-', linewidth=2.5, markersize=8, label='Avg Path Length (normalized)')

ax.set_xlabel('Threshold (θ)', fontsize=13)
ax.set_ylabel('Normalized Value (0-1)', fontsize=13)
ax.set_title('Normalized Network Metrics Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('comparison_plots/normalized_metrics_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_plots/normalized_metrics_comparison.png")
plt.close()

# Clean up checkpoint
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) == 0:
        os.rmdir(checkpoint_dir)
    print("\n✓ Checkpoint files cleaned up")

print("\n" + "="*80)
print("NETWORK METRICS ANALYSIS COMPLETE!")
print("="*80)
print("\nOutput files:")
print("  • comparison_plots/network_metrics_vs_theta.png")
print("  • comparison_plots/normalized_metrics_comparison.png")
print("  • comparison_plots/network_metrics_statistics.csv")
print("="*80)