
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_summary.txt"

summary = """
=======================================================
GRAPH-BASED FINANCIAL FRAUD DETECTION SYSTEM
DATASET SUMMARY REPORT
=======================================================

1. DATASET INFORMATION
Dataset Name: PaySim
Total Transactions: 6,362,620
Dataset File Size: 470.67 MB
Total Columns: 11

2. TRANSACTION DISTRIBUTION
CASH_IN: 1,399,284
CASH_OUT: 2,237,500
DEBIT: 41,432
PAYMENT: 2,151,495
TRANSFER: 532,909

3. FRAUD DISTRIBUTION
Legitimate Transactions: 6,354,407
Fraudulent Transactions: 8,213
Fraud Percentage: 0.1291%

4. FRAUD BY TRANSACTION TYPE
CASH_OUT Fraud: 4,116
TRANSFER Fraud: 4,097

5. TRANSACTION AMOUNT ANALYSIS
Average Fraud Amount: 1,467,967.30
Average Legitimate Amount: 178,197.04
Minimum Fraud Amount: 0
Maximum Fraud Amount: 10,000,000

6. ACCOUNT RELATIONSHIP ANALYSIS
Unique Sender Accounts: 6,353,307
Unique Receiver Accounts: 2,722,362
Total Unique Accounts: 9,073,900
Unique Fraud Senders: 8,213
Unique Fraud Receivers: 8,169

7. IMPORTANT OBSERVATIONS
- The dataset contains a highly imbalanced fraud distribution.
- Fraudulent transactions occur in CASH_OUT and TRANSFER.
- Fraudulent transactions have a higher average amount.
- Sender and receiver accounts can be represented as graph nodes.
- Transactions can be represented as directed graph edges.
- Graph analysis may help identify suspicious account relationships.

8. PROJECT TECHNOLOGY
Python
Pandas
NumPy
Scikit-learn
NetworkX
Matplotlib
Seaborn
Plotly
Streamlit
SQLite

=======================================================
END OF REPORT
=======================================================
"""

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(summary, encoding="utf-8")

print("Dataset summary report created successfully!")
print("Report location:", REPORT_PATH)
