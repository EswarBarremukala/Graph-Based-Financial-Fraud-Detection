
import pandas as pd
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"
REPORT_PATH = PROJECT_ROOT / "reports"

print("=" * 60)
print("GRAPH ANALYSIS SUMMARY REPORT")
print("=" * 60)

# Load sample data
df = pd.read_csv(DATA_PATH, nrows=1000)

# Build graph
G = nx.MultiDiGraph()

for _, row in df.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        amount=row["amount"],
        transaction_type=row["type"],
        step=row["step"]
    )

# Undirected graph for connectivity
U = G.to_undirected()

# Basic statistics
total_accounts = G.number_of_nodes()
total_transactions = G.number_of_edges()
total_components = nx.number_connected_components(U)

# Account degree statistics
in_degrees = dict(G.in_degree())
out_degrees = dict(G.out_degree())

highest_receiver = max(in_degrees, key=in_degrees.get)
highest_sender = max(out_degrees, key=out_degrees.get)

# Transaction amount statistics
total_amount = df["amount"].sum()
average_amount = df["amount"].mean()

# Generate report
report = f"""
GRAPH-BASED FINANCIAL FRAUD DETECTION
GRAPH ANALYSIS SUMMARY
========================================

DATASET INFORMATION
-------------------
Transactions analyzed: {len(df)}
Unique accounts: {total_accounts}
Transaction connections: {total_transactions}

NETWORK ANALYSIS
----------------
Connected components: {total_components}
Largest component size: {
    max(len(c) for c in nx.connected_components(U))
}

ACCOUNT ANALYSIS
----------------
Highest incoming transaction account: {highest_receiver}
Incoming transactions: {in_degrees[highest_receiver]}

Highest outgoing transaction account: {highest_sender}
Outgoing transactions: {out_degrees[highest_sender]}

TRANSACTION AMOUNT ANALYSIS
---------------------------
Total transaction amount: {total_amount:.2f}
Average transaction amount: {average_amount:.2f}

IMPORTANT OBSERVATIONS
----------------------
1. Multiple accounts participate in repeated transactions.
2. Some accounts receive more transactions than others.
3. Transaction networks contain disconnected account groups.
4. Network relationships can support suspicious activity analysis.
5. High activity does not automatically indicate fraud.

NOTE
----
This report uses the first 1000 PaySim transactions.
It is exploratory graph analysis, not a confirmed fraud report.
"""

output_path = REPORT_PATH / "graph_analysis_summary.txt"

output_path.write_text(report, encoding="utf-8")

print(report)
print("\nReport saved at:", output_path)
print("\nGraph analysis summary completed!")
