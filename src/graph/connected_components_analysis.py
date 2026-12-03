
import pandas as pd
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

print("=" * 60)
print("CONNECTED COMPONENTS ANALYSIS")
print("=" * 60)

# Load sample transactions
df = pd.read_csv(DATA_PATH, nrows=1000)

# Build directed transaction graph
G = nx.MultiDiGraph()

for _, row in df.iterrows():
    G.add_edge(row["nameOrig"], row["nameDest"])

# Convert to undirected graph for connectivity analysis
U = G.to_undirected()

# Find connected components
components = list(nx.connected_components(U))

print("\nTotal accounts:", U.number_of_nodes())
print("Total transaction connections:", U.number_of_edges())
print("Number of connected components:", len(components))

# Sort components by size
components = sorted(components, key=len, reverse=True)

print("\nTOP 10 CONNECTED COMPONENTS")

for i, component in enumerate(components[:10], start=1):
    print(
        f"Component {i}:",
        len(component),
        "accounts"
    )

# Save component information
component_data = []

for i, component in enumerate(components, start=1):
    for account in component:
        component_data.append({
            "account": account,
            "component_id": i,
            "component_size": len(component)
        })

result = pd.DataFrame(component_data)

output_path = PROJECT_ROOT / "reports" / "connected_components.csv"
result.to_csv(output_path, index=False)

print("\nResults saved at:", output_path)
print("\nConnected components analysis completed!")
