
# Graph-Based Fraud Detection Features

## Project
Graph-Based Financial Fraud Detection System

## Objective
Extract account-level relationship features from financial transactions
to support machine learning-based fraud detection.

## Planned Graph Features

| Feature | Description |
|---|---|
| sender_transaction_count | Total transactions sent by an account |
| receiver_transaction_count | Total transactions received by an account |
| sender_unique_receivers | Number of unique receiver accounts |
| receiver_unique_senders | Number of unique sender accounts |
| sender_total_amount | Total amount sent by an account |
| receiver_total_amount | Total amount received by an account |

## Additional Planned Features

- Account in-degree
- Account out-degree
- Account degree centrality
- Account PageRank
- Connected component size
- Account transaction activity

## Data Sources

- nameOrig
- nameDest
- amount
- type
- step

## Important Considerations

1. Fraud labels must not be used to construct graph features.
2. Graph features must not use future transactions when predicting
   fraud at a particular point in time.
3. Account identifiers will be retained for joining features,
   but not automatically treated as numerical model inputs.
4. High activity does not automatically indicate fraud.
5. Feature usefulness will be evaluated using appropriate
   fraud detection metrics.

## Planned Output

data/processed/graph_features.csv
