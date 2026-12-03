
# Temporal Graph Feature Design

## Objective
Generate graph features using only historical transactions.

## Time Column
step

## Processing Strategy
1. Sort transactions by step.
2. Group transactions having the same step.
3. Calculate graph features from previously processed steps.
4. Assign historical features to all transactions in the current step.
5. Update account statistics after processing the complete step.
6. Continue to the next step.

## Planned Features

### Sender Features
- Previous sender transaction count
- Previous unique receivers
- Previous total amount sent

### Receiver Features
- Previous receiver transaction count
- Previous unique senders
- Previous total amount received

## Leakage Prevention
- Current-step transactions must not influence each other.
- Future transactions must not influence historical features.
- isFraud must not be used to construct graph features.
- Fraud labels are retained only for model training and evaluation.

## Output
data/processed/temporal_graph_features.csv
