
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"
REPORT_PATH = PROJECT_ROOT / "reports"

print("=" * 60)
print("REAL PAYSIM TRANSACTION GRAPH")
print("=" * 60)

# Read only the first 1000 transactions
df = pd.read_csv(DATA_PATH, nrows=1000)

print("\nTransactions loaded:", len(df))

# Create a directed graph
G = nx.MultiDiGraph()

# Add transaction connections
for _, row in df.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        amount=row["amount"],
        transaction_type=row["type"],
        step=row["step"]
    )

print("\nNumber of accounts:", G.number_of_nodes())
print("Number of transactions:", G.number_of_edges())

# Display a few transactions
print("\nFirst 10 graph connections:")

for u, v, data in list(G.edges(data=True))[:10]:
    print(
        u, "->", v,
        "| Amount:", data["amount"],
        "| Type:", data["transaction_type"]
    )

# Draw a manageable subset of the graph
edges_to_draw = list(G.edges(keys=True, data=True))[:100]
H = nx.MultiDiGraph()
H.add_edges_from(edges_to_draw)

plt.figure(figsize=(14, 10))

pos = nx.spring_layout(H, seed=42, k=0.5)

nx.draw_networkx(
    H,
    pos,
    with_labels=False,
    node_size=30,
    node_color="skyblue",
    edge_color="gray",
    arrows=True,
    arrowsize=6,
    width=0.5
)

plt.title("PaySim Financial Transaction Network (Sample)")
plt.axis("off")
plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "paysim_sample_graph.png"
plt.savefig(chart_path, dpi=300)
plt.show()

print("\nGraph visualization saved at:", chart_path)
print("\nReal sample graph created successfully!")
