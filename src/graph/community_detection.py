
import pandas as pd
import networkx as nx
from pathlib import Path
from networkx.algorithms import community

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

print("=" * 60)
print("TRANSACTION NETWORK COMMUNITY DETECTION")
print("=" * 60)

# Load sample transactions
df = pd.read_csv(DATA_PATH, nrows=1000)

# Build undirected graph
G = nx.Graph()

for _, row in df.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        weight=row["amount"]
    )

print("\nAccounts:", G.number_of_nodes())
print("Connections:", G.number_of_edges())

# Detect communities
communities = list(
    community.greedy_modularity_communities(G, weight="weight")
)

# Sort by community size
communities = sorted(
    communities,
    key=len,
    reverse=True
)

print("\nNumber of communities detected:", len(communities))

print("\nTOP 10 COMMUNITIES")

for i, group in enumerate(communities[:10], start=1):
    print(
        f"Community {i}:",
        len(group),
        "accounts"
    )

# Save account-to-community mapping
community_data = []

for community_id, group in enumerate(communities, start=1):
    for account in group:
        community_data.append({
            "account": account,
            "community_id": community_id,
            "community_size": len(group)
        })

result = pd.DataFrame(community_data)

output_path = PROJECT_ROOT / "reports" / "community_detection.csv"
result.to_csv(output_path, index=False)

print("\nResults saved at:", output_path)
print("\nCommunity detection completed!")
