
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_decisions.txt"

report = """
=======================================================
DATA PREPROCESSING DECISION REPORT
GRAPH-BASED FINANCIAL FRAUD DETECTION
=======================================================

1. MISSING VALUES
Missing values found: 0
Decision: No missing-value treatment required.

2. DUPLICATE RECORDS
Duplicates within individual chunks: 0
Global duplicate records detected: 0
Total unique records: 6,362,620
Verification method: 64-bit row hashing with SQLite.
Decision: No duplicate records detected.
No records deleted.

3. DATA TYPES
All inspected columns have appropriate data types.
Decision: No conversion currently required.

4. INVALID VALUES
Negative amounts: 0
Negative balances: 0
Invalid fraud labels: 0
Invalid flagged-fraud labels: 0
Unexpected transaction types: 0
Decision: No invalid-value removal required.

5. BALANCE INVESTIGATION
Balance mismatches vary by transaction type.
Merchant receiver balances remain unchanged in all
PAYMENT transactions.

6. FRAUD-RELATED BALANCE PATTERNS
CASH_OUT:
Fraud sender mismatch: 0.58%
Fraud receiver mismatch: 13.24%

TRANSFER:
Fraud sender mismatch: 0.51%
Fraud receiver mismatch: 99.95%

7. PREPROCESSING DECISIONS
- Preserve the original dataset.
- Do not delete balance mismatch records.
- Do not treat all unchanged balances as errors.
- Investigate transaction-specific balance behaviour.
- Consider balance mismatch indicators as candidate features.
- Evaluate possible post-transaction data leakage.

8. DATASET STATUS
Initial data quality investigation completed.
Data cleaning decisions documented.
Original dataset remains unchanged.

=======================================================
END OF REPORT
=======================================================
"""

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(report, encoding="utf-8")

print("Preprocessing decision report created successfully!")
print("Saved at:", REPORT_PATH)
