<p align="center">
  <img src="project-banner.png.png" alt="Graph-Based Financial Fraud Detection" width="100%">
</p>

@'
# Graph-Based Financial Fraud Detection System

A machine learning project that investigates financial fraud detection using traditional transaction features and historical transaction-network features. The project includes data analysis, temporal graph feature engineering, Random Forest experiments, and an interactive Streamlit dashboard.

## 1. Project Overview

Financial fraud detection is challenging because fraudulent transactions represent a very small proportion of total transactions. This project investigates whether historical relationships between sender and receiver accounts can provide additional information for identifying potentially fraudulent transactions.

Three Random Forest models were developed and evaluated:

1. Baseline Random Forest
2. Receiver Graph Random Forest
3. Full Graph Random Forest

The models were compared using a chronological train-validation-test split.

**Experimental conclusion:** The Baseline Random Forest achieved the strongest overall test performance. The graph-enhanced models did not outperform the baseline in this experiment.

## 2. Project Objectives

- Analyze financial transaction data.
- Identify patterns in fraudulent and legitimate transactions.
- Represent financial transactions as a directed account network.
- Engineer historical transaction relationship features.
- Prevent future-information and same-time-step leakage.
- Train and compare machine learning models.
- Evaluate different fraud classification thresholds.
- Build an interactive dashboard for transaction analysis and fraud prediction.

## 3. Dataset

**Dataset:** PaySim Financial Transactions (Simulated)

The dataset contains simulated financial transactions with the following characteristics:

| Description | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Legitimate transactions | 6,354,407 |
| Fraudulent transactions | 8,213 |
| Fraud prevalence | Approximately 0.1291% |
| Time steps | 743 |

Important dataset columns:

| Column | Description |
|---|---|
| step | Transaction time step |
| type | Transaction type |
| amount | Transaction amount |
| nameOrig | Sender account identifier |
| oldbalanceOrg | Sender balance before transaction |
| newbalanceOrig | Sender balance after transaction |
| nameDest | Receiver account identifier |
| oldbalanceDest | Receiver balance before transaction |
| newbalanceDest | Receiver balance after transaction |
| isFraud | Fraud label |
| isFlaggedFraud | System-generated fraud flag |

**Dataset note:** PaySim is a simulated dataset. Its transaction amounts must not be interpreted as actual Indian Rupees or real-world financial transactions.

The original dataset is not included in this repository because large data files are excluded through `.gitignore`.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| NetworkX | Transaction graph analysis |
| SQLite | Historical graph state storage |
| Streamlit | Interactive dashboard |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |
| Joblib | Model serialization |

## 5. Transaction Graph Architecture

The transaction network is represented as a directed weighted multigraph using NetworkX `MultiDiGraph`.

### Nodes
Each unique account represents a node.

### Edges
Each transaction represents a directed edge:

`Sender Account -> Receiver Account`

Transaction edges contain information such as:

- Transaction amount
- Transaction type
- Transaction time step

The graph structure supports account relationship analysis, transaction connectivity analysis, and investigation of suspicious account activity.

## 6. Temporal Graph Feature Engineering

Six historical graph features were engineered.

| Feature | Description |
|---|---|
| previous_sender_transaction_count | Number of transactions previously sent by the sender |
| previous_receiver_transaction_count | Number of transactions previously received by the receiver |
| previous_sender_unique_receivers | Number of unique receivers previously contacted by the sender |
| previous_receiver_unique_senders | Number of unique senders previously connected to the receiver |
| previous_sender_total_amount | Total amount previously sent by the sender |
| previous_receiver_total_amount | Total amount previously received by the receiver |

### Historical Processing Strategy

Transactions are processed chronologically using the `step` column.

1. Sort transactions by time step.
2. Group transactions belonging to the same step.
3. Calculate graph features using previously processed steps.
4. Assign the historical features to all transactions in the current step.
5. Update account statistics after processing the complete step.
6. Continue to the next step.

### Leakage Prevention

- Transactions from the current step do not influence one another's historical features.
- Future transactions are not used.
- Fraud labels are not used to construct graph features.
- Account identifiers are retained for feature joining but are not automatically used as numerical model inputs.

The historical graph state is maintained using SQLite during feature extraction.

## 7. Data Preparation and Model Splitting

A chronological split was used to preserve transaction order.

| Dataset | Time steps | Transactions | Fraud cases |
|---|---|---:|---:|
| Training | 1–520 | 6,082,007 | 5,781 |
| Validation | 521–632 | 191,155 | 1,188 |
| Testing | 633–743 | 89,458 | 1,244 |

### Training Sample

The training sample retained all fraudulent transactions and sampled 2% of legitimate transactions.

| Class | Records |
|---|---:|
| Legitimate | 121,520 |
| Fraudulent | 5,781 |
| Total | 127,301 |

Validation and test datasets retained their natural class distributions.

Post-transaction balance fields, system-generated fraud flags, and account identifiers were excluded from the model inputs.

The model features were:

- step
- type
- amount
- oldbalanceOrg
- oldbalanceDest

## 8. Model Configuration

All three models used `RandomForestClassifier` with the following configuration:

```python
RandomForestClassifier(
    n_estimators=120,
    max_depth=16,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)
