import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os
from tqdm import tqdm

print("="*80)
print("STOCK MARKET NETWORK CONSTRUCTION - MULTI-THRESHOLD ANALYSIS")
print("="*80)

# Read the stock data CSV file
input_file = 'nifty200_stock_data.csv'
df = pd.read_csv(input_file)

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

print(f"\nData Shape: {df.shape}")
print(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")
print(f"Number of Unique Stocks: {df['Symbol'].nunique()}")
print(f"Number of Trading Days: {df['Date'].nunique()}")

# Step 1: Calculate Stock Returns
print("\n" + "="*80)
print("STEP 1: Calculating Stock Returns")
print("="*80)

df = df.sort_values(['Symbol', 'Date'])
df['Return'] = df.groupby('Symbol')['Close'].transform(
    lambda x: np.log(x) - np.log(x.shift(1))
)
df = df.dropna(subset=['Return'])

print(f"Returns calculated for {df['Symbol'].nunique()} stocks")

# Step 2: Create Return Matrix
print("\n" + "="*80)
print("STEP 2: Creating Return Matrix")
print("="*80)

return_matrix = df.pivot(index='Date', columns='Symbol', values='Return')
return_matrix = return_matrix.fillna(0)

print(f"Return Matrix Shape: {return_matrix.shape}")

# Step 3: Calculate Correlation Matrix
print("\n" + "="*80)
print("STEP 3: Calculating Correlation Matrix")
print("="*80)

correlation_matrix = return_matrix.corr()

print(f"Correlation Matrix Shape: {correlation_matrix.shape}")
print(f"Correlation Range: [{correlation_matrix.min().min():.4f}, {correlation_matrix.max().max():.4f}]")

# Step 4: Determine Optimal Threshold
print("\n" + "="*80)
print("STEP 4: Determining Optimal Threshold")
print("="*80)

def calculate_consistency(theta, corr_matrix):
    """Calculate consistency function G_theta"""
    n = len(corr_matrix)
    adj_matrix = (np.abs(corr_matrix.values) >= theta).astype(int)
    np.fill_diagonal(adj_matrix, 0)
    
    degree = adj_matrix.sum(axis=1)
    corr_sum = np.abs(corr_matrix.values).sum(axis=1) - 1
    
    if np.std(degree) == 0 or np.std(corr_sum) == 0:
        return 0
    
    consistency = np.corrcoef(degree, corr_sum)[0, 1]
    return consistency if not np.isnan(consistency) else 0

# Test different threshold values
theta_values = np.arange(0, 1.0, 0.05)
consistency_values = []

print("Testing threshold values...")
for theta in tqdm(theta_values, desc="Computing G(θ)"):
    G_theta = calculate_consistency(theta, correlation_matrix)
    consistency_values.append(G_theta)

optimal_idx = np.argmax(consistency_values)
optimal_theta = theta_values[optimal_idx]

print(f"\nOptimal Threshold: θ = {optimal_theta:.2f}")
print(f"Maximum Consistency: G(θ) = {consistency_values[optimal_idx]:.4f}")

# Plot consistency function
plt.figure(figsize=(10, 6))
plt.plot(theta_values, consistency_values, 'b-', linewidth=2)
plt.axvline(x=optimal_theta, color='r', linestyle='--', 
            label=f'Optimal θ = {optimal_theta:.2f}')
plt.xlabel('Threshold (θ)', fontsize=12)
plt.ylabel('Consistency G(θ)', fontsize=12)
plt.title('Consistency Function for Threshold Selection', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('threshold_consistency.png', dpi=300, bbox_inches='tight')
print("\n✓ Consistency plot saved as 'threshold_consistency.png'")
plt.close()

# Step 5: Construct Networks for Multiple Thresholds
print("\n" + "="*80)
print("STEP 5: Constructing Networks for Multiple Thresholds")
print("="*80)

# Define thresholds to analyze
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

print(f"\nBuilding networks for θ = {thresholds}")

# Get company info for node attributes
company_info = df[['Symbol', 'Company_Name', 'Industry']].drop_duplicates()
stocks = correlation_matrix.columns.tolist()

for theta in tqdm(thresholds, desc="Building networks"):
    # Create folder
    folder_name = f"theta_{theta:.2f}"
    os.makedirs(folder_name, exist_ok=True)
    
    # Create weighted adjacency matrix
    W = np.abs(correlation_matrix.values)
    W[W < theta] = 0
    np.fill_diagonal(W, 0)
    
    # Create NetworkX graph
    G = nx.Graph()
    G.add_nodes_from(stocks)
    
    # Add edges
    for i in range(len(stocks)):
        for j in range(i+1, len(stocks)):
            if W[i, j] > 0:
                G.add_edge(stocks[i], stocks[j], weight=W[i, j])
    
    # Save adjacency matrix
    adjacency_df = pd.DataFrame(W, index=stocks, columns=stocks)
    adjacency_df.to_csv(f'{folder_name}/adjacency_matrix.csv')
    
    # Save edge list
    edge_list = []
    for u, v, data in G.edges(data=True):
        edge_list.append({
            'Source': u,
            'Target': v,
            'Weight': data['weight']
        })
    edge_df = pd.DataFrame(edge_list)
    edge_df.to_csv(f'{folder_name}/edge_list.csv', index=False)
    
    # Save node list
    node_list = []
    for node in G.nodes():
        degree = G.degree(node)
        node_list.append({
            'Symbol': node,
            'Degree': degree
        })
    node_df = pd.DataFrame(node_list)
    node_df = node_df.merge(company_info, on='Symbol', how='left')
    node_df = node_df.sort_values('Degree', ascending=False)
    node_df.to_csv(f'{folder_name}/node_list.csv', index=False)
    
    # Create network visualization
    print(f"\n  Creating network visualization for θ = {theta:.2f}...")
    
    # Use largest connected component for visualization if disconnected
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G_viz = G.subgraph(largest_cc).copy()
        print(f"    Visualizing largest component ({len(largest_cc)} nodes)")
    else:
        G_viz = G
    
    # Create figure
    plt.figure(figsize=(16, 16))
    
    # Create layout (spring layout works well for most networks)
    pos = nx.spring_layout(G_viz, k=1.5, iterations=50, seed=42)
    
    # Node sizes based on degree
    node_degrees = dict(G_viz.degree())
    node_sizes = [node_degrees[node] * 15 for node in G_viz.nodes()]
    
    # Node colors by industry
    industries = {}
    for node in G_viz.nodes():
        ind = company_info[company_info['Symbol'] == node]['Industry'].values
        industries[node] = ind[0] if len(ind) > 0 else 'Unknown'
    
    unique_industries = list(set(industries.values()))
    color_map = plt.cm.tab20(np.linspace(0, 1, len(unique_industries)))
    industry_colors = {ind: color_map[i] for i, ind in enumerate(unique_industries)}
    node_colors = [industry_colors[industries[node]] for node in G_viz.nodes()]
    
    # Draw network
    nx.draw_networkx_edges(G_viz, pos, alpha=0.1, width=0.3, edge_color='gray')
    nx.draw_networkx_nodes(G_viz, pos, node_size=node_sizes, 
                          node_color=node_colors, alpha=0.7,
                          edgecolors='black', linewidths=0.5)
    
    # Label only top 15 nodes by degree
    top_nodes = sorted(node_degrees.items(), key=lambda x: x[1], reverse=True)[:15]
    top_node_labels = {node: node for node, _ in top_nodes}
    nx.draw_networkx_labels(G_viz, pos, labels=top_node_labels, 
                           font_size=7, font_weight='bold')
    
    plt.title(f'NIFTY 200 Stock Market Network (θ = {theta:.2f})\n' + 
              f'Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()} | ' +
              f'Density: {nx.density(G):.3f}',
              fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'{folder_name}/network_visualization.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"    ✓ Visualization saved")
    
    # Print network stats
    print(f"\n  θ = {theta:.2f}:")
    print(f"    Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    print(f"    Density: {nx.density(G):.4f}")
    print(f"    Connected: {nx.is_connected(G)}")
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        print(f"    Largest component: {len(largest_cc)} nodes")

print("\n" + "="*80)
print("NETWORK CONSTRUCTION COMPLETE!")
print("="*80)
print(f"\nCreated {len(thresholds)} networks in folders:")
for theta in thresholds:
    print(f"  - theta_{theta:.2f}/")
print("\nEach folder contains:")
print("  • adjacency_matrix.csv")
print("  • edge_list.csv")
print("  • node_list.csv")
print("\n" + "="*80)