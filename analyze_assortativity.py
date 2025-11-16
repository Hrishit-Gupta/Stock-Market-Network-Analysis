import pandas as pd
import numpy as np
import networkx as nx
import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt

print("="*80)
print("ASSORTATIVITY ANALYSIS (Degree-Based)")
print("="*80)

# Define thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Create comparison_plots folder
os.makedirs('comparison_plots', exist_ok=True)

# Checkpoint setup
checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = f'{checkpoint_dir}/assortativity_checkpoint.pkl'

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    print("\n✓ Found checkpoint file. Loading previous progress...")
    with open(checkpoint_file, 'rb') as f:
        results = pickle.load(f)
    print(f"  Loaded results for {len(results)} thresholds")
else:
    results = {}

print("\nComputing assortativity for all thresholds...")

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
    
    # Calculate degree assortativity coefficient
    print("  Computing degree assortativity...")
    if G.number_of_edges() > 0:
        assortativity = nx.degree_assortativity_coefficient(G, weight='weight')
    else:
        assortativity = 0.0
    
    print(f"  Degree assortativity: {assortativity:.4f}")
    
    # Store results
    results[theta_str] = {
        'theta': theta,
        'assortativity': assortativity,
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges()
    }
    
    # Save checkpoint
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print("  ✓ Checkpoint saved")

print("\n" + "="*80)
print("CREATING ASSORTATIVITY VISUALIZATION")
print("="*80)

# Create DataFrame for plotting
assort_data = []
for theta_str in [f"{t:.2f}" for t in thresholds]:
    assort_data.append(results[theta_str])

assort_df = pd.DataFrame(assort_data)

# Plot: Assortativity vs threshold
plt.figure(figsize=(10, 6))
plt.plot(assort_df['theta'], assort_df['assortativity'], 
         'o-', linewidth=2.5, markersize=10, color='darkgreen')
plt.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Random mixing (r=0)')
plt.xlabel('Threshold (θ)', fontsize=13)
plt.ylabel('Degree Assortativity Coefficient', fontsize=13)
plt.title('Degree Assortativity vs Threshold', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('comparison_plots/assortativity_vs_theta.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: comparison_plots/assortativity_vs_theta.png")
plt.close()

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

assort_df_display = assort_df.copy()
assort_df_display['theta'] = assort_df_display['theta'].apply(lambda x: f"{x:.2f}")
assort_df_display.columns = ['Theta', 'Assortativity', 'Nodes', 'Edges']

print("\n" + assort_df_display.to_string(index=False))

# Save to CSV
assort_df_display.to_csv('comparison_plots/assortativity_statistics.csv', index=False)
print("\n✓ Saved: comparison_plots/assortativity_statistics.csv")

# Interpretation guide
print("\n" + "="*80)
print("INTERPRETATION GUIDE")
print("="*80)
print("""
Degree Assortativity Coefficient (r):
  • r > 0: Assortative mixing (high-degree nodes connect to high-degree nodes)
  • r = 0: Random mixing (no preference)
  • r < 0: Disassortative mixing (high-degree nodes connect to low-degree nodes)
  
Range: -1 ≤ r ≤ 1
""")

# Additional analysis: Degree correlation scatter plots
print("\nGenerating degree correlation scatter plots...")

fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

for idx, theta in enumerate(thresholds):
    theta_str = f"{theta:.2f}"
    folder = f"theta_{theta_str}"
    
    # Load graph
    adj_df = pd.read_csv(f'{folder}/adjacency_matrix.csv', index_col=0)
    G = nx.from_pandas_adjacency(adj_df)
    
    # Get degree pairs for connected nodes
    source_degrees = []
    target_degrees = []
    
    for u, v in G.edges():
        source_degrees.append(G.degree(u))
        target_degrees.append(G.degree(v))
    
    ax = axes[idx]
    if len(source_degrees) > 0:
        ax.scatter(source_degrees, target_degrees, alpha=0.5, s=20)
        ax.set_xlabel('Source Node Degree', fontsize=10)
        ax.set_ylabel('Target Node Degree', fontsize=10)
        ax.set_title(f'θ = {theta_str} (r = {results[theta_str]["assortativity"]:.3f})', 
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No edges', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(f'θ = {theta_str}', fontsize=11, fontweight='bold')

# Remove the extra subplot
axes[-1].axis('off')

plt.suptitle('Degree Correlation Scatter Plots', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('comparison_plots/degree_correlation_scatters.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_plots/degree_correlation_scatters.png")
plt.close()

# Clean up checkpoint
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) == 0:
        os.rmdir(checkpoint_dir)
    print("\n✓ Checkpoint files cleaned up")

print("\n" + "="*80)
print("ASSORTATIVITY ANALYSIS COMPLETE!")
print("="*80)
print("\nOutput files:")
print("  • comparison_plots/assortativity_vs_theta.png")
print("  • comparison_plots/degree_correlation_scatters.png")
print("  • comparison_plots/assortativity_statistics.csv")
print("="*80)