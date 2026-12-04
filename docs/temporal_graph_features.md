# Temporal Graph Feature Engineering



## 1. Objective



Generate account-level graph features using historical financial transactions to support machine learning-based fraud detection.



## 2. Time Column



- `step`



Transactions are processed chronologically using the transaction time-step column.



## 3. Processing Strategy



The temporal graph feature extraction process follows these steps:



1\. Sort transactions by time step.

2\. Group transactions having the same time step.

3\. Calculate graph features using previously processed transactions only.

4\. Assign historical features to all transactions in the current time step.

5\. Update account statistics after processing the complete time step.

6\. Continue to the next time step.



The feature extraction process uses SQLite-backed historical account statistics to manage the large transaction dataset.



## 4. Implemented Temporal Graph Features



Six historical graph features were implemented.



### Sender Features



| Feature | Description |

|---|---|

| `previous_sender_transaction_count` | Number of previous transactions sent by the sender |

| `previous_sender_unique_receivers` | Number of unique receivers previously contacted by the sender |

| `previous_sender_total_amount` | Total amount previously sent by the sender |



### Receiver Features



| Feature | Description |

|---|---|

| `previous_receiver_transaction_count` | Number of previous transactions received by the receiver |

| `previous_receiver_unique_senders` | Number of unique senders previously associated with the receiver |

| `previous_receiver_total_amount` | Total amount previously received by the receiver |



## 5. Leakage Prevention



The following measures were implemented:



1\. Transactions within the same time step do not influence each other's graph features.

2\. Future transactions are not used to calculate historical features.

3\. The `isFraud` column is not used during graph feature construction.

4\. Fraud labels are retained only for model training and evaluation.

5\. Historical account statistics are updated only after all transactions in the current time step have received their features.



## 6. Output



Generated feature dataset:



`data/processed/temporal_graph_features.csv`



The generated features are subsequently used in the machine learning pipeline.



## 7. Implementation



The temporal graph feature extraction script is:



`src/graph/extract_temporal_graph_features.py`



The implementation uses SQLite-backed historical state management to support processing millions of transactions efficiently.
