import pandas as pd
import numpy as np
import networkx as nx
import os
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

print("="*80)
print("SIMILARITY ANALYSIS (Jaccard & Cosine)")
print("="*80)

# Define thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# Create comparison_plots folder
os.makedirs('comparison_plots', exist_ok=True)

# Checkpoint setup
checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = f'{checkpoint_dir}/similarity_checkpoint.pkl'

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    print("\n✓ Found checkpoint file. Loading previous progress...")
    with open(checkpoint_file, 'rb') as f:
        checkpoint_data = pickle.load(f)
        jaccard_results = checkpoint_data.get('jaccard', {})
        cosine_results = checkpoint_data.get('cosine', {})
    print(f"  Loaded results for {len(jaccard_results)} thresholds")
else:
    jaccard_results = {}
    cosine_results = {}

print("\nComputing similarity scores for all thresholds...")
print("Note: Computing only for connected node pairs\n")

for theta in thresholds:
    theta_str = f"{theta:.2f}"
    
    # Skip if already computed
    if theta_str in jaccard_results and theta_str in cosine_results:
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
    
    # Get list of edges
    edges = list(G.edges())
    
    if len(edges) == 0:
        print("  Warning: No edges in network, skipping...")
        jaccard_results[theta_str] = pd.DataFrame()
        cosine_results[theta_str] = pd.DataFrame()
        continue
    
    # 1. JACCARD SIMILARITY
    print(f"  Computing Jaccard similarity for {len(edges)} edge pairs...")
    jaccard_scores = []
    
    for u, v in tqdm(edges, desc="  Jaccard", leave=False):
        # Get neighbors
        neighbors_u = set(G.neighbors(u))
        neighbors_v = set(G.neighbors(v))
        
        # Calculate Jaccard similarity
        intersection = len(neighbors_u & neighbors_v)
        union = len(neighbors_u | neighbors_v)
        
        if union > 0:
            jaccard = intersection / union
        else:
            jaccard = 0.0
        
        jaccard_scores.append({
            'node1': u,
            'node2': v,
            'jaccard_similarity': jaccard
        })
    
    jaccard_df = pd.DataFrame(jaccard_scores)
    jaccard_df.to_csv(f'{folder}/similarity_jaccard.csv', index=False)
    print(f"  ✓ Saved Jaccard similarity to {folder}/similarity_jaccard.csv")
    jaccard_results[theta_str] = jaccard_df
    
    # 2. COSINE SIMILARITY
    print(f"  Computing Cosine similarity for {len(edges)} edge pairs...")
    
    # Create adjacency matrix as numpy array
    adj_matrix = adj_df.values
    
    # Compute cosine similarity between all node pairs
    cos_sim_matrix = cosine_similarity(adj_matrix)
    
    # Extract only for connected edges
    cosine_scores = []
    node_list = list(adj_df.index)
    
    for u, v in tqdm(edges, desc="  Cosine", leave=False):
        u_idx = node_list.index(u)
        v_idx = node_list.index(v)
        
        cosine = cos_sim_matrix[u_idx, v_idx]
        
        cosine_scores.append({
            'node1': u,
            'node2': v,
            'cosine_similarity': cosine
        })
    
    cosine_df = pd.DataFrame(cosine_scores)
    cosine_df.to_csv(f'{folder}/similarity_cosine.csv', index=False)
    print(f"  ✓ Saved Cosine similarity to {folder}/similarity_cosine.csv")
    cosine_results[theta_str] = cosine_df
    
    # Save checkpoint
    checkpoint_data = {
        'jaccard': jaccard_results,
        'cosine': cosine_results
    }
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    print("  ✓ Checkpoint saved")

print("\n" + "="*80)
print("CREATING SIMILARITY COMPARISON PLOTS")
print("="*80)

# Summary statistics
jaccard_stats = []
cosine_stats = []

for theta in thresholds:
    theta_str = f"{theta:.2f}"
    
    if theta_str in jaccard_results and not jaccard_results[theta_str].empty:
        jac_df = jaccard_results[theta_str]
        jaccard_stats.append({
            'theta': theta,
            'mean': jac_df['jaccard_similarity'].mean(),
            'median': jac_df['jaccard_similarity'].median(),
            'std': jac_df['jaccard_similarity'].std(),
            'min': jac_df['jaccard_similarity'].min(),
            'max': jac_df['jaccard_similarity'].max()
        })
    
    if theta_str in cosine_results and not cosine_results[theta_str].empty:
        cos_df = cosine_results[theta_str]
        cosine_stats.append({
            'theta': theta,
            'mean': cos_df['cosine_similarity'].mean(),
            'median': cos_df['cosine_similarity'].median(),
            'std': cos_df['cosine_similarity'].std(),
            'min': cos_df['cosine_similarity'].min(),
            'max': cos_df['cosine_similarity'].max()
        })

jaccard_stats_df = pd.DataFrame(jaccard_stats)
cosine_stats_df = pd.DataFrame(cosine_stats)

# Plot 1: Mean similarity vs threshold
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Jaccard
ax1 = axes[0]
ax1.plot(jaccard_stats_df['theta'], jaccard_stats_df['mean'], 'o-', 
         linewidth=2.5, markersize=10, color='blue', label='Mean')
ax1.fill_between(jaccard_stats_df['theta'], 
                  jaccard_stats_df['mean'] - jaccard_stats_df['std'],
                  jaccard_stats_df['mean'] + jaccard_stats_df['std'],
                  alpha=0.3, color='blue', label='±1 Std Dev')
ax1.set_xlabel('Threshold (θ)', fontsize=12)
ax1.set_ylabel('Jaccard Similarity', fontsize=12)
ax1.set_title('Jaccard Similarity vs Threshold', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Cosine
ax2 = axes[1]
ax2.plot(cosine_stats_df['theta'], cosine_stats_df['mean'], 'o-', 
         linewidth=2.5, markersize=10, color='red', label='Mean')
ax2.fill_between(cosine_stats_df['theta'], 
                  cosine_stats_df['mean'] - cosine_stats_df['std'],
                  cosine_stats_df['mean'] + cosine_stats_df['std'],
                  alpha=0.3, color='red', label='±1 Std Dev')
ax2.set_xlabel('Threshold (θ)', fontsize=12)
ax2.set_ylabel('Cosine Similarity', fontsize=12)
ax2.set_title('Cosine Similarity vs Threshold', fontsize=13, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_plots/similarity_vs_theta.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: comparison_plots/similarity_vs_theta.png")
plt.close()

# Plot 2: Similarity distributions
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

for idx, theta in enumerate(thresholds):
    theta_str = f"{theta:.2f}"
    ax = axes[idx]
    
    if theta_str in jaccard_results and not jaccard_results[theta_str].empty:
        jac_vals = jaccard_results[theta_str]['jaccard_similarity']
        ax.hist(jac_vals, bins=30, alpha=0.7, color='blue', label='Jaccard', edgecolor='black')
    
    if theta_str in cosine_results and not cosine_results[theta_str].empty:
        cos_vals = cosine_results[theta_str]['cosine_similarity']
        ax.hist(cos_vals, bins=30, alpha=0.7, color='red', label='Cosine', edgecolor='black')
    
    ax.set_xlabel('Similarity Score', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_title(f'θ = {theta_str}', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

# Remove extra subplot
axes[-1].axis('off')

plt.tight_layout()
plt.savefig('comparison_plots/similarity_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: comparison_plots/similarity_distributions.png")
plt.close()

# Summary statistics tables
print("\n" + "="*80)
print("JACCARD SIMILARITY STATISTICS")
print("="*80)

jaccard_display = jaccard_stats_df.copy()
jaccard_display['theta'] = jaccard_display['theta'].apply(lambda x: f"{x:.2f}")
jaccard_display.columns = ['Theta', 'Mean', 'Median', 'Std', 'Min', 'Max']
print("\n" + jaccard_display.to_string(index=False))

jaccard_display.to_csv('comparison_plots/jaccard_similarity_statistics.csv', index=False)

print("\n" + "="*80)
print("COSINE SIMILARITY STATISTICS")
print("="*80)

cosine_display = cosine_stats_df.copy()
cosine_display['theta'] = cosine_display['theta'].apply(lambda x: f"{x:.2f}")
cosine_display.columns = ['Theta', 'Mean', 'Median', 'Std', 'Min', 'Max']
print("\n" + cosine_display.to_string(index=False))

cosine_display.to_csv('comparison_plots/cosine_similarity_statistics.csv', index=False)

# Clean up checkpoint
if os.path.exists(checkpoint_file):
    os.remove(checkpoint_file)
    if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) == 0:
        os.rmdir(checkpoint_dir)
    print("\n✓ Checkpoint files cleaned up")

print("\n" + "="*80)
print("SIMILARITY ANALYSIS COMPLETE!")
print("="*80)
print("\nOutput files:")
print("  • theta_X.XX/similarity_jaccard.csv (for each threshold)")
print("  • theta_X.XX/similarity_cosine.csv (for each threshold)")
print("  • comparison_plots/similarity_vs_theta.png")
print("  • comparison_plots/similarity_distributions.png")
print("  • comparison_plots/jaccard_similarity_statistics.csv")
print("  • comparison_plots/cosine_similarity_statistics.csv")
print("="*80)