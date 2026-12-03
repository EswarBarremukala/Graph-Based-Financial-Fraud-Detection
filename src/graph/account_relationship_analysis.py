
import pandas as pd
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

print("=" * 60)
print("ACCOUNT RELATIONSHIP ANALYSIS")
print("=" * 60)

# Load 1000 transactions
df = pd.read_csv(DATA_PATH, nrows=1000)

# Build graph
G = nx.MultiDiGraph()

for _, row in df.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        amount=row["amount"],
        transaction_type=row["type"]
    )

# Calculate account activity
account_data = []

for account in G.nodes():
    incoming = G.in_degree(account)
    outgoing = G.out_degree(account)

    account_data.append({
        "account": account,
        "incoming_transactions": incoming,
        "outgoing_transactions": outgoing,
        "total_activity": incoming + outgoing
    })

result = pd.DataFrame(account_data)

# Top 10 receivers
print("\nTOP 10 RECEIVER ACCOUNTS")

top_receivers = result.sort_values(
    "incoming_transactions", ascending=False
).head(10)

print(top_receivers.to_string(index=False))

# Top 10 senders
print("\nTOP 10 SENDER ACCOUNTS")

top_senders = result.sort_values(
    "outgoing_transactions", ascending=False
).head(10)

print(top_senders.to_string(index=False))

# Top 10 active accounts
print("\nTOP 10 MOST ACTIVE ACCOUNTS")

top_active = result.sort_values(
    "total_activity", ascending=False
).head(10)

print(top_active.to_string(index=False))

# Save results
output_path = PROJECT_ROOT / "reports" / "account_relationship_analysis.csv"

result.to_csv(output_path, index=False)

print("\nAnalysis saved at:", output_path)
print("\nAccount relationship analysis completed!")
