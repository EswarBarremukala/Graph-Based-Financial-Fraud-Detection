
# Financial Transaction Graph Design

## 1. Project
Graph-Based Financial Fraud Detection System

## 2. Graph Type
Directed Weighted Multigraph using NetworkX MultiDiGraph.

## 3. Nodes
Each unique bank account represents one node.

Node attributes:
- Account ID
- Account type (Customer or Merchant)

## 4. Edges
Each financial transaction represents one directed edge.

Direction:
Sender Account -> Receiver Account

Edge attributes:
- Transaction amount
- Transaction type
- Transaction time step

## 5. Dataset Columns

Sender: nameOrig
Receiver: nameDest
Amount: amount
Transaction Type: type
Time: step
Fraud Label: isFraud

## 6. Graph Library
NetworkX

## 7. Planned Graph Analysis
- Node degree analysis
- In-degree and out-degree
- Weighted degree
- Account connectivity
- Shared receiver analysis
- Connected component analysis
- Community detection
- Suspicious relationship analysis

## 8. Memory Management
The complete dataset contains more than 6.3 million
transactions.

Graph construction will use a memory-conscious
sampling and batching strategy.

## 9. Fraud Label Handling
Fraud labels will not be used to construct graph
topology or predictive graph features.

Training and testing graph information will be
separated to prevent data leakage.
