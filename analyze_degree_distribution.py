import pandas as pd
import numpy as np
import networkx as nx
import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import stats

print("="*80)
print("DEGREE DISTRIBUTION ANALYSIS")
print("="*80)

# Define thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Create comparison_plots folder
os.makedirs('comparison_plots', exist_ok=True)

# Checkpoint setup
checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = f'{checkpoint_dir}/degree_dist_checkpoint.pkl'

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    print("\n✓ Found checkpoint file. Loading previous progress...")
    with open(checkpoint_file, 'rb') as f:
        results = pickle.load(f)
    print(f"  Loaded results for {len(results)} thresholds")
else:
    results = {}

print("\nAnalyzing degree distributions for all thresholds...")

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
    
    # Get degree sequence
    degrees = [d for n, d in G.degree()]
    
    # Calculate statistics
    degree_stats = {
        'theta': theta,
        'mean_degree': np.mean(degrees),
        'median_degree': np.median(degrees),
        'std_degree': np.std(degrees),
        'min_degree': np.min(degrees),
        'max_degree': np.max(degrees),
        'degree_sequence': degrees
    }
    
    # Store in results
    results[theta_str] = degree_stats
    
    print(f"  Mean degree: {degree_stats['mean_degree']:.2f}")
    print(f"  Degree range: [{degree_stats['min_degree']}, {degree_stats['max_degree']}]")
    
    # Save checkpoint
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print("  ✓ Checkpoint saved")

print("\n" + "="*80)
print("CREATING DEGREE DISTRIBUTION PLOTS")
print("="*80)

# Create 7 subplots for degree distributions
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

for idx, theta in enumerate(thresholds):
    theta_str = f"{theta:.2f}"
    degrees = results[theta_str]['degree_sequence']
    
    ax = axes[idx]
    
    # Plot histogram
    ax.hist(degrees, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    
    # Add statistics text
    mean_deg = results[theta_str]['mean_degree']
    max_deg = results[theta_str]['max_degree']
    ax.axvline(mean_deg, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_deg:.1f}')
    
    ax.set_xlabel('Degree', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title(f'θ = {theta_str} (Max degree: {max_deg})', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

# Remove the extra subplot
axes[-1].axis('off')

plt.tight_layout()
plt.savefig('comparison_plots/degree_distribution.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: comparison_plots/degree_distribution.png")
plt.close()

# Summary statistics table
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

summary_stats = []
for theta in thresholds:
    theta_str = f"{theta:.2f}"
    stats = results[theta_str]
    summary_stats.append({
        'Theta': theta_str,
        'Mean_Degree': stats['mean_degree'],
        'Median_Degree': stats['median_degree'],
        'Std_Degree': stats['std_degree'],
        'Min_Degree': stats['min_degree'],
        'Max_Degree': stats['max_degree']
    })

summary_df = pd.DataFrame(summary_stats)
summary_df.to_csv('comparison_plots/degree_distribution_statistics.csv', index=False)

print("\n" + summary_df.to_string(index=False))

# Additional plot: Degree statistics vs threshold
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Mean, Median, Max degree vs theta
ax1 = axes[0]
ax1.plot(thresholds, summary_df['Mean_Degree'], 'o-', linewidth=2, markersize=8, label='Mean')
ax1.plot(thresholds, summary_df['Median_Degree'], 's-', linewidth=2, markersize=8, label='Median')
ax1.plot(thresholds, summary_df['Max_Degree'], '^-', linewidth=2, markersize=8, label='Max')
ax1.set_xlabel('Threshold (θ)', fontsize=12)
ax1.set_ylabel('Degree', fontsize=12)
ax1.set_title('Degree Statistics vs Threshold', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Standard deviation vs theta
ax2 = axes[1]
ax2.plot(thresholds, summary_df['Std_Degree'], 'o-', linewidth=2, markersize=8, color='purple')
ax2.set_xlabel('Threshold (θ)', fontsize=12)
ax2.set_ylabel('Standard Deviation of Degree', fontsize=12)
ax2.set_title('Degree Variability vs Threshold', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_plots/degree_statistics_vs_theta.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_plots/degree_statistics_vs_theta.png")
plt.close()

# Log-log plot to check for power-law distribution
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

for idx, theta in enumerate(thresholds):
    theta_str = f"{theta:.2f}"
    degrees = results[theta_str]['degree_sequence']
    
    # Calculate degree distribution
    degree_counts = {}
    for d in degrees:
        degree_counts[d] = degree_counts.get(d, 0) + 1
    
    # Sort by degree
    sorted_degrees = sorted(degree_counts.keys())
    counts = [degree_counts[d] for d in sorted_degrees]
    
    ax = axes[idx]
    ax.loglog(sorted_degrees, counts, 'o', markersize=6, alpha=0.7)
    ax.set_xlabel('Degree (log scale)', fontsize=10)
    ax.set_ylabel('Frequency (log scale)', fontsize=10)
    ax.set_title(f'θ = {theta_str}', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')

# Remove the extra subplot
axes[-1].axis('off')

plt.suptitle('Log-Log Degree Distribution (Power-Law Check)', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('comparison_plots/degree_distribution_loglog.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_plots/degree_distribution_loglog.png")
plt.close()

# Clean up checkpoint
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) == 0:
        os.rmdir(checkpoint_dir)
    print("\n✓ Checkpoint files cleaned up")

print("\n" + "="*80)
print("DEGREE DISTRIBUTION ANALYSIS COMPLETE!")
print("="*80)
print("\nOutput files:")
print("  • comparison_plots/degree_distribution.png (7 subplots)")
print("  • comparison_plots/degree_distribution_loglog.png")
print("  • comparison_plots/degree_statistics_vs_theta.png")
print("  • comparison_plots/degree_distribution_statistics.csv")
print("="*80)