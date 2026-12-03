
import pandas as pd
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

print("=" * 60)
print("HIGH-ACTIVITY ACCOUNT ANALYSIS")
print("=" * 60)

df = pd.read_csv(DATA_PATH, nrows=1000)

G = nx.MultiDiGraph()

for _, row in df.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        amount=row["amount"]
    )

account_data = []

for account in G.nodes():
    account_data.append({
        "account": account,
        "incoming": G.in_degree(account),
        "outgoing": G.out_degree(account),
        "total_activity": G.in_degree(account) + G.out_degree(account)
    })

result = pd.DataFrame(account_data)

# Calculate statistical threshold
mean_activity = result["total_activity"].mean()
std_activity = result["total_activity"].std()

threshold = mean_activity + (2 * std_activity)

print("\nAverage account activity:", round(mean_activity, 2))
print("Standard deviation:", round(std_activity, 2))
print("Suspicious activity threshold:", round(threshold, 2))

# Identify high-activity accounts
suspicious = result[
    result["total_activity"] > threshold
].copy()

suspicious = suspicious.sort_values(
    "total_activity", ascending=False
)

print("\nHIGH-ACTIVITY ACCOUNT CANDIDATES")
print(suspicious.to_string(index=False))

print("\nNumber of flagged candidates:", len(suspicious))

# Save results
output_path = PROJECT_ROOT / "reports" / "suspicious_account_candidates.csv"
suspicious.to_csv(output_path, index=False)

print("\nResults saved at:", output_path)
print("\nHigh-activity account analysis completed!")
