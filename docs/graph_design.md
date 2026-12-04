# Financial Transaction Graph Design



## 1. Project



Graph-Based Financial Fraud Detection System



## 2. Graph Architecture



The conceptual transaction network is designed as a directed weighted multigraph using NetworkX `MultiDiGraph`.



Each financial transaction represents a directed relationship between two accounts.



The implemented temporal feature extraction pipeline maintains historical account relationships using SQLite-backed statistics.



## 3. Nodes



Each unique bank account represents one node.



### Node Attributes



- Account ID

- Account type (Customer or Merchant)



## 4. Edges



Each financial transaction represents one directed edge.



### Direction



Sender Account â†’ Receiver Account



### Edge Attributes



- Transaction amount

- Transaction type

- Transaction time step



## 5. Dataset Columns



| Attribute | PaySim Column |

|---|---|

| Sender | `nameOrig` |

| Receiver | `nameDest` |

| Amount | `amount` |

| Transaction Type | `type` |

| Time | `step` |

| Fraud Label | `isFraud` |



## 6. Graph Technology



- NetworkX â€” conceptual directed transaction graph representation

- SQLite â€” historical account statistics and temporal graph feature extraction

- Python â€” data processing and feature engineering



## 7. Implemented Graph Processing



The implemented temporal graph feature pipeline:



- Processes transactions chronologically.

- Maintains historical sender and receiver statistics.

- Extracts six historical graph features.

- Prevents same-time-step information leakage.

- Updates account statistics after processing each complete time step.



## 8. Additional Planned Graph Analysis



The following analyses are potential future enhancements:



- Node degree analysis

- In-degree and out-degree

- Weighted degree

- Account connectivity

- Shared receiver analysis

- Connected component analysis

- Community detection

- Suspicious relationship analysis



These should not be considered completed features unless separately implemented and verified.



## 9. Memory Management



The PaySim dataset contains more than 6.3 million transactions.



SQLite-backed historical state management is used in the implemented temporal feature extraction pipeline to support large-scale processing without requiring the complete transaction network to remain in memory.



## 10. Fraud Label Handling



- Fraud labels are not used to construct graph topology or predictive graph features.

- The `isFraud` column is retained for model training and evaluation.

- Historical features use only transactions from earlier time steps.

- Current-step transactions do not influence each other's historical features.



## 11. Future Enhancements



Potential improvements include:



- Full transaction graph construction and visualization.

- Account centrality analysis.

- Community detection.

- Suspicious account relationship identification.

- Advanced graph-based fraud detection models.
