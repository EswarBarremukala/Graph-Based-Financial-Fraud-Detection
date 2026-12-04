# Graph-Based Fraud Detection Features



## 1. Project



Graph-Based Financial Fraud Detection System



## 2. Objective



Extract historical account-level relationship features from financial transactions to support machine learning-based fraud detection.



## 3. Implemented Temporal Graph Features



Six historical graph features have been implemented.



| Feature | Description |

|---|---|

| `previous_sender_transaction_count` | Number of previous transactions sent by an account |

| `previous_receiver_transaction_count` | Number of previous transactions received by an account |

| `previous_sender_unique_receivers` | Number of unique receivers previously contacted by an account |

| `previous_receiver_unique_senders` | Number of unique senders previously associated with an account |

| `previous_sender_total_amount` | Total amount previously sent by an account |

| `previous_receiver_total_amount` | Total amount previously received by an account |



## 4. Additional Features for Future Development



The following features are potential future enhancements and are not part of the six implemented temporal features:



- Account in-degree

- Account out-degree

- Account degree centrality

- Account PageRank

- Connected component size

- Account transaction activity



## 5. Data Sources



The following PaySim transaction columns are used during feature extraction:



- `nameOrig` â€” Sender account identifier

- `nameDest` â€” Receiver account identifier

- `amount` â€” Transaction amount

- `type` â€” Transaction type

- `step` â€” Transaction time step



## 6. Important Considerations



1\. Fraud labels must not be used to construct graph features.

2\. Graph features must not use future transactions when predicting fraud.

3\. Account identifiers are retained for feature extraction and joining but are not automatically treated as numerical model inputs.

4\. High account activity does not automatically indicate fraudulent behavior.

5\. Feature usefulness is evaluated using appropriate fraud detection metrics.

6\. Transactions within the same time step must not influence each other's historical features.



## 7. Output



Generated temporal graph feature dataset:



`data/processed/temporal_graph_features.csv`



## 8. Implementation



Feature extraction script:



`src/graph/extract_temporal_graph_features.py`



The implementation uses SQLite-backed historical account statistics to process large transaction datasets efficiently.
