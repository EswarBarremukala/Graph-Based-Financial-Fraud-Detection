
import networkx as nx
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

REPORT_PATH = PROJECT_ROOT / "reports"

print("=" * 60)
print("SAMPLE FINANCIAL TRANSACTION GRAPH")
print("=" * 60)

# Create a directed multigraph
G = nx.MultiDiGraph()

# Sample transactions
transactions = [
    ("C100", "C200", 5000, "TRANSFER"),
    ("C101", "C200", 8000, "TRANSFER"),
    ("C200", "C300", 3000, "CASH_OUT"),
    ("C300", "C400", 2000, "TRANSFER"),
    ("C100", "C300", 1500, "TRANSFER"),
    ("C200", "C400", 4000, "CASH_OUT")
]

# Add transactions to graph
for sender, receiver, amount, transaction_type in transactions:

    G.add_edge(
        sender,
        receiver,
        amount=amount,
        transaction_type=transaction_type
    )

# Display graph information
print("\nNumber of accounts:", G.number_of_nodes())

print("Number of transactions:", G.number_of_edges())

print("\nAccounts in the graph:")

print(list(G.nodes()))

print("\nTransaction connections:")

for sender, receiver, key, data in G.edges(
    keys=True,
    data=True
):

    print(
        sender,
        "->",
        receiver,
        "| Amount:",
        data["amount"],
        "| Type:",
        data["transaction_type"]
    )

# Calculate degree information
print("\nACCOUNT DEGREE ANALYSIS")

for account in G.nodes():

    print(
        account,
        "| In-degree:", G.in_degree(account),
        "| Out-degree:", G.out_degree(account)
    )

# Visualize graph
plt.figure(figsize=(10, 7))

pos = nx.spring_layout(G, seed=42)

nx.draw_networkx_nodes(
    G,
    pos,
    node_color="skyblue",
    node_size=1800
)

nx.draw_networkx_labels(
    G,
    pos,
    font_size=10,
    font_weight="bold"
)

nx.draw_networkx_edges(
    G,
    pos,
    arrows=True,
    arrowsize=20,
    connectionstyle="arc3,rad=0.1"
)

edge_labels = {
    (u, v, k): f"{data['amount']}"
    for u, v, k, data in G.edges(
        keys=True,
        data=True
    )
}

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels=edge_labels,
    font_size=8,
    label_pos=0.5
)

plt.title("Sample Financial Transaction Network")

plt.axis("off")

plt.tight_layout()

REPORT_PATH.mkdir(parents=True, exist_ok=True)

chart_path = REPORT_PATH / "sample_transaction_graph.png"

plt.savefig(chart_path, dpi=300)

plt.show()

print("\nGraph visualization saved at:", chart_path)

print("\nSample graph created successfully!")
