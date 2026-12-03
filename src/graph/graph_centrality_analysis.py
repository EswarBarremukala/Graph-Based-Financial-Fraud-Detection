
import pandas as pd
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

print("=" * 60)
print("GRAPH CENTRALITY ANALYSIS")
print("=" * 60)

# Load sample transactions
df = pd.read_csv(DATA_PATH, nrows=1000)

# Create directed graph
G = nx.DiGraph()

for _, row in df.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        weight=row["amount"]
    )

print("\nAccounts:", G.number_of_nodes())
print("Unique directed connections:", G.number_of_edges())

# Calculate centrality measures
degree = nx.degree_centrality(G)
betweenness = nx.betweenness_centrality(G, normalized=True)
pagerank = nx.pagerank(G, weight="weight")

# Combine results
result = pd.DataFrame({
    "account": list(G.nodes()),
    "degree_centrality": [degree[n] for n in G.nodes()],
    "betweenness_centrality": [betweenness[n] for n in G.nodes()],
    "pagerank": [pagerank[n] for n in G.nodes()]
})

# Display top 10 by each measure
print("\nTOP 10 DEGREE CENTRALITY")
print(
    result.nlargest(10, "degree_centrality")
    .to_string(index=False)
)

print("\nTOP 10 BETWEENNESS CENTRALITY")
print(
    result.nlargest(10, "betweenness_centrality")
    .to_string(index=False)
)

print("\nTOP 10 PAGERANK")
print(
    result.nlargest(10, "pagerank")
    .to_string(index=False)
)

# Save results
output_path = PROJECT_ROOT / "reports" / "graph_centrality_analysis.csv"
result.to_csv(output_path, index=False)

print("\nResults saved at:", output_path)
print("\nGraph centrality analysis completed!")
