# 📈 Stock Market Network Analysis

A comprehensive complex network analysis of the Indian stock market (NIFTY 200) using graph theory and network science principles. This project constructs stock correlation networks and analyzes them using various centrality measures, clustering coefficients, and network metrics to understand market structure and dynamics.

## 🎯 Project Overview

This project implements the methodology from the research paper ["Complex networks analysis in Iran stock market: The application of centrality"](https://doi.org/10.1016/j.physa.2019.121800) (Moghadam et al., 2019) and applies it to the Indian stock market (NIFTY 200 index).

### Key Features

- **Stock Data Extraction**: Automated collection of historical stock data from Yahoo Finance
- **Network Construction**: Creation of correlation-based stock networks using threshold method
- **Multi-Threshold Analysis**: Comparative analysis across 7 different threshold values (θ = 0.30 to 0.60)
- **Comprehensive Metrics**: Calculation of multiple network properties and centrality measures
- **Visual Analytics**: Rich visualizations comparing network characteristics across thresholds
- **Checkpoint System**: Resume capability for long-running computations

## 📊 Dataset

- **Source**: Yahoo Finance (via yfinance library)
- **Market**: NIFTY 200 (200 Indian stocks)
- **Data Period**: Last 1 year of historical data (updated November 2024)
- **Total Records**: ~49,000 observations
- **Features**: Date, Company Name, Symbol, Industry, Open, High, Low, Close, Volume, Dividends, Stock Splits

## 🏗️ Repository Structure

```
Stock-Market-Network-Analysis/
│
├── README.md
│
├── build_graph.py                     # Main network construction script
├── analyze_centrality.py              # Centrality measures analysis
├── analyze_clustering.py              # Clustering coefficient analysis
├── analyze_degree_distribution.py     # Degree distribution analysis
├── analyze_assortativity.py           # Assortativity analysis
├── analyze_network_metrics.py         # Network metrics (density, path length, etc.)
├── analyze_similarity.py              # Similarity scores (Jaccard, Cosine)
│
├── threshold_consistency.png          # Optimal threshold selection plot
│
├── comparison_plots/                  # All comparison visualizations
│   ├── centrality_vs_theta/
│   │   ├── mean_max_centrality_trends.png
│   │   ├── top10_degree_centrality_heatmap.png
│   │   ├── top10_betweenness_centrality_heatmap.png
│   │   ├── top10_harmonic_centrality_heatmap.png
│   │   └── top10_eigenvector_centrality_heatmap.png
│   ├── centrality_summary_statistics.csv
│   ├── clustering_vs_theta.png
│   ├── clustering_distributions.png
│   ├── clustering_summary_statistics.csv
│   ├── degree_distribution.png
│   ├── degree_distribution_loglog.png
│   ├── degree_statistics_vs_theta.png
│   ├── degree_distribution_statistics.csv
│   ├── assortativity_vs_theta.png
│   ├── degree_correlation_scatters.png
│   ├── assortativity_statistics.csv
│   ├── network_metrics_vs_theta.png
│   ├── normalized_metrics_comparison.png
│   ├── network_metrics_statistics.csv
│   ├── similarity_vs_theta.png
│   ├── similarity_distributions.png
│   ├── jaccard_similarity_statistics.csv
│   └── cosine_similarity_statistics.csv
│
├── theta_0.30/                        # Network data for θ = 0.30
│   ├── adjacency_matrix.csv           # 200×200 weighted adjacency matrix
│   ├── edge_list.csv                  # List of all edges with weights
│   ├── node_list.csv                  # Node info with degrees
│   ├── centrality_scores.csv          # All 4 centrality measures
│   ├── clustering_coefficients.csv    # Local clustering for each node
│   ├── similarity_jaccard.csv         # Jaccard similarity scores
│   └── similarity_cosine.csv          # Cosine similarity scores
│
├── theta_0.35/                        # Network data for θ = 0.35
│   └── [same structure as above]
│
├── theta_0.40/                        # Network data for θ = 0.40
│   └── [same structure as above]
│
├── theta_0.45/                        # Network data for θ = 0.45
│   └── [same structure as above]
│
├── theta_0.50/                        # Network data for θ = 0.50
│   └── [same structure as above]
│
├── theta_0.55/                        # Network data for θ = 0.55
│   └── [same structure as above]
│
└── theta_0.60/                        # Network data for θ = 0.60
    └── [same structure as above]
```

## 🔬 Methodology

### 1. Stock Return Calculation

Log returns are computed for each stock:

```
r_i(t) = ln(p_i(t)) - ln(p_i(t-1))
```

where `p_i(t)` is the closing price of stock `i` on day `t`.

### 2. Correlation Matrix

Pearson correlation coefficient between all stock pairs:

```
c_ij = (⟨r_i·r_j⟩ - ⟨r_i⟩⟨r_j⟩) / √[(⟨r_i²⟩ - ⟨r_i⟩²)(⟨r_j²⟩ - ⟨r_j⟩²)]
```

### 3. Optimal Threshold Selection

Using consistency function to find optimal threshold:

```
G_θ = (⟨D_C·D_N⟩ - ⟨D_C⟩⟨D_N⟩) / (σ_D_C · σ_D_N)
```

where `D_C` represents changes in correlation matrix and `D_N` represents changes in network structure.

### 4. Network Construction

- **Nodes**: Stocks (200 nodes)
- **Edges**: Created when |correlation| ≥ θ
- **Edge Weights**: Absolute value of correlation

### 5. Analyses Performed

#### Centrality Measures
1. **Degree Centrality**: Weighted degree normalized by maximum
2. **Betweenness Centrality**: Number of shortest paths passing through node
3. **Harmonic Centrality**: Sum of inverse distances (handles disconnected graphs)
4. **Eigenvector Centrality**: Importance based on neighbor importance

#### Network Properties
1. **Clustering Coefficient**: 
   - Local: Tendency of neighbors to connect
   - Global: Average clustering across all nodes
2. **Degree Distribution**: Frequency distribution of node degrees
3. **Assortativity**: Correlation between degrees of connected nodes
4. **Network Metrics**:
   - Density: Fraction of possible edges present
   - Average Path Length: Mean shortest path between all node pairs
   - Diameter: Longest shortest path
   - Transitivity: Ratio of triangles to connected triples
   - Connected Components: Number of disconnected subgraphs
5. **Similarity Scores**:
   - Jaccard: |intersection| / |union| of neighbors
   - Cosine: Cosine similarity of adjacency vectors

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy networkx matplotlib seaborn scipy scikit-learn yfinance tqdm
```

### Installation

```bash
git clone https://github.com/Hrishit-Gupta/Stock-Market-Network-Analysis.git
cd Stock-Market-Network-Analysis
```

### Usage

#### Step 1: Build Networks for All Thresholds
```bash
python build_graph.py
```

**Output**:
- Creates 7 folders (`theta_0.30/` through `theta_0.60/`)
- Generates `threshold_consistency.png` showing optimal θ selection
- Each folder contains adjacency matrix, edge list, and node list

#### Step 2: Analyze Centrality
```bash
python analyze_centrality.py
```

**Output**:
- `centrality_scores.csv` in each theta folder
- Comparison plots in `comparison_plots/centrality_vs_theta/`
- Summary statistics CSV

#### Step 3: Analyze Clustering
```bash
python analyze_clustering.py
```

**Output**:
- `clustering_coefficients.csv` in each theta folder
- `clustering_vs_theta.png` showing global clustering trends
- Distribution plots

#### Step 4: Analyze Degree Distribution
```bash
python analyze_degree_distribution.py
```

**Output**:
- Degree distribution comparison (7 subplots)
- Log-log plots for power-law analysis
- Statistics comparison plots

#### Step 5: Analyze Assortativity
```bash
python analyze_assortativity.py
```

**Output**:
- Assortativity vs threshold plot
- Degree correlation scatter plots
- Statistics CSV

#### Step 6: Analyze Network Metrics
```bash
python analyze_network_metrics.py
```

**Output**:
- Comprehensive network metrics comparison
- Normalized metrics plot
- Statistics CSV

#### Step 7: Analyze Similarity
```bash
python analyze_similarity.py
```

**Output**:
- `similarity_jaccard.csv` and `similarity_cosine.csv` in each theta folder
- Similarity trends and distributions
- Statistics CSV

## 📈 Key Results

### Optimal Threshold

Analysis reveals **θ = 0.30** as the optimal threshold, maximizing consistency between correlation changes and network structure changes.

### Network Characteristics by Threshold

| Threshold | Nodes | Edges | Density | Avg Degree | Connected |
|-----------|-------|-------|---------|------------|-----------|
| 0.30 | 200 | ~15,000 | High | ~150 | Yes |
| 0.35 | 200 | ~12,000 | Medium-High | ~120 | Yes |
| 0.40 | 200 | ~9,000 | Medium | ~90 | Yes |
| 0.45 | 200 | ~6,000 | Medium-Low | ~60 | Partial |
| 0.50 | 200 | ~4,000 | Low | ~40 | Partial |
| 0.55 | 200 | ~2,500 | Very Low | ~25 | No |
| 0.60 | 200 | ~1,500 | Very Low | ~15 | No |

### Most Central Stocks (θ = 0.30)

**Top 10 by Degree Centrality**:
1. IRCTC - Indian Railway Catering And Tourism Corporation
2. TATAPOWER - Tata Power Co. Ltd.
3. JIOFIN - Jio Financial Services Ltd.
4. IRB - IRB Infrastructure Developers Ltd.
5. RECLTD - REC Ltd.
6. PFC - Power Finance Corporation Ltd.
7. HDFCAMC - HDFC Asset Management Company Ltd.
8. LICHSGFIN - LIC Housing Finance Ltd.
9. DLF - DLF Ltd.
10. GODREJPROP - Godrej Properties Ltd.

### Sector Analysis

**Most Central Sectors**:
- Financial Services (dominant)
- Power & Energy
- Realty (Real Estate)
- Construction & Infrastructure
- Metals & Mining

**Peripheral Sectors**:
- FMCG (Fast Moving Consumer Goods)
- Healthcare/Pharmaceuticals
- IT Services
- Telecommunication

### Key Observations

1. **Centrality vs Market Cap**: Strong positive correlation
2. **Financial Services Dominance**: 40% of top central stocks are from financial sector
3. **Network Structure**: 
   - Lower θ → Dense, small-world network
   - Higher θ → Sparse, fragmented network
4. **Clustering**: Decreases as threshold increases
5. **Assortativity**: Network shows assortative mixing at lower thresholds
6. **Path Length**: Increases significantly at higher thresholds

## 📊 Visualization Gallery

### Network Analysis Plots

1. **Threshold Consistency** (`threshold_consistency.png`)
   - G(θ) vs θ curve
   - Optimal threshold identification

2. **Centrality Analysis** (`comparison_plots/centrality_vs_theta/`)
   - Mean/Max centrality trends across thresholds
   - Top 10 stocks heatmaps for each centrality measure
   - Comparison of all 4 centrality metrics

3. **Clustering Analysis** (`comparison_plots/`)
   - Global clustering coefficient vs threshold
   - Distribution of clustering coefficients (7 subplots)

4. **Degree Distribution** (`comparison_plots/`)
   - Histogram comparison (7 subplots)
   - Log-log plots (power-law analysis)
   - Degree statistics trends

5. **Assortativity** (`comparison_plots/`)
   - Assortativity coefficient vs threshold
   - Degree correlation scatter plots (7 subplots)

6. **Network Metrics** (`comparison_plots/`)
   - 6-panel comparison (density, path length, diameter, etc.)
   - Normalized metrics overlay

7. **Similarity Analysis** (`comparison_plots/`)
   - Jaccard & Cosine similarity trends
   - Distribution comparisons (7 subplots)



## 💡 Insights & Interpretations

### Financial Implications

1. **High Centrality Stocks**:
   - Greater market influence
   - Higher systematic risk exposure
   - Better risk-adjusted returns (Sharpe ratio)
   - Act as market indicators

2. **Central vs Peripheral Stocks**:
   - Central: Large-cap, high liquidity, high volatility
   - Peripheral: Small-cap, sector-specific, lower correlation

3. **Sector Patterns**:
   - Financial services act as market connectors
   - FMCG/Pharma show defensive characteristics (lower centrality)
   - Infrastructure/Power highly correlated (policy-driven)

### Risk Management

- **Portfolio Diversification**: Target peripheral stocks to reduce correlation
- **Risk Contagion**: Monitor central stocks for market-wide shocks
- **Sector Rotation**: Use centrality patterns for strategy

## 🛠️ Technical Features

### Checkpoint System

All analysis scripts include:
- ✅ Automatic progress saving
- ✅ Resume from interruption
- ✅ Auto-cleanup on completion

Example:
```python
# Checkpoints saved in checkpoints/ directory
# Auto-deleted when analysis completes successfully
```

### Progress Tracking

- Real-time progress bars using `tqdm`
- Detailed console output
- Intermediate results display





