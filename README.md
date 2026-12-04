# Graph-Based Financial Fraud Detection System

A machine learning project that investigates financial fraud detection using traditional transaction features and historical transaction-network features. The project includes data analysis, temporal graph feature engineering, Random Forest experiments, and an interactive Streamlit dashboard.

<p align="center">
  <img src="project-banner.png.png" alt="Graph-Based Financial Fraud Detection" width="100%">
</p>

---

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

### Important Dataset Columns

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

`Sender Account → Receiver Account`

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
```

### Models Developed

**1. Baseline Temporal Random Forest**

Uses traditional transaction features to identify potentially fraudulent transactions.

**2. Receiver Graph Random Forest**

Combines traditional transaction features with historical receiver-related graph features.

**3. Full Graph Random Forest**

Combines traditional transaction features with all six historical graph features.

## 9. Model Evaluation and Results

The models were evaluated on the chronological test dataset containing 89,458 transactions.

The following metrics were used:

- Average Precision (AP)
- ROC-AUC
- Precision
- Recall
- F1-score
- Confusion Matrix

### Test Performance Comparison

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Baseline Random Forest | 0.9149 | 0.9978 |
| Receiver Graph Random Forest | 0.8881 | 0.9964 |
| Full Graph Random Forest | 0.8762 | 0.9955 |

### Experimental Findings

- The Baseline Random Forest achieved the highest Average Precision.
- The Baseline Random Forest achieved the highest ROC-AUC.
- Graph-enhanced models did not improve overall performance in this experiment.
- Different classification thresholds provide different precision-recall trade-offs.
- Fraud detection requires careful evaluation because fraudulent transactions are highly imbalanced.

**Selected model:** Baseline Temporal Random Forest.

## 10. Streamlit Dashboard

The project includes an interactive dashboard developed using Streamlit and Plotly.

### Dashboard Modules

| Module | Description |
|---|---|
| Overview | Displays project summary and key fraud statistics |
| Fraud Prediction | Supports individual transaction fraud prediction |
| Transaction Analysis | Provides transaction-level analysis and classification |
| Graph Intelligence | Visualizes account relationships and transaction networks |
| Model Performance | Displays model evaluation metrics and comparisons |

The dashboard provides interactive visualizations to help users explore transaction patterns and understand model predictions.

## 11. Project Structure

```text
Graph-Based-Financial-Fraud-Detection/
│
├── assets/
│   └── style.css
│
├── dashboard/
│   └── __init__.py
│
├── docs/
│   ├── experiment_results.md
│   ├── graph_design.md
│   ├── graph_features_design.md
│   └── temporal_graph_features.md
│
├── reports/
│
├── screenshots/
│   ├── 01-overview.png
│   ├── 02-fraud-prediction.png
│   ├── 03-transaction-analysis.png
│   ├── 04-graph-intelligence.png
│   └── 05-model-performance.png
│
├── src/
│   ├── graph/
│   └── [Data analysis and machine learning scripts]
│
├── tests/
│   └── test_temporal_graph.py
│
├── app.py
├── main.py
├── requirements.txt
├── requirements-dev.txt
├── project-banner.png.png
├── LICENSE
├── README.md
└── .gitignore
```

**Note:** Large datasets, processed files, and trained model artifacts are excluded from GitHub through `.gitignore`. The dashboard requires the relevant data and model files to be available locally before execution.

## 12. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/EswarBarremukala/Graph-Based-Financial-Fraud-Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Graph-Based-Financial-Fraud-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```
### Optional: Install Development Dependencies and Run Tests

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
### Step 6: Prepare Required Data and Model Files

The original dataset, processed transaction files, and trained model artifacts are not included in this GitHub repository.

Before launching the dashboard, obtain the required files from the project owner or prepare them using the documented data-processing and model-training workflow.

At minimum, the dashboard requires:

**Trained model:**

```text
models/
└── baseline_temporal_rf.joblib
```

**Processed data:**

```text
data/
└── processed/
    └── paysim_cleaned.csv
```

Additional processed graph and transaction files may also be required by individual dashboard modules. Refer to the file paths used in `app.py` before running the application.

**Important:** A fresh GitHub clone does not contain these data and model artifacts. The complete dashboard cannot run until the required files are available in their expected locations.

### Step 7: Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 13. Limitations

- The project uses a simulated PaySim financial transaction dataset.
- The dataset does not represent actual banking transactions.
- Fraudulent transactions are highly imbalanced.
- Training uses undersampling of legitimate transactions.
- Graph-enhanced models did not outperform the baseline model in the current experiment.
- Model performance may vary on real-world financial transaction data.
- The trained model and large data files must be obtained separately.

## 14. Future Enhancements

- Explore alternative graph-based fraud detection approaches.
- Investigate Graph Neural Networks.
- Experiment with additional temporal graph features.
- Evaluate the models on other financial transaction datasets.
- Explore probability calibration and threshold optimization.
- Improve dashboard deployment and accessibility.
- Investigate model explainability techniques.

## 15. Conclusion

This project explores the use of historical transaction relationships for financial fraud detection.

Three Random Forest models were developed and compared using chronological evaluation. Although graph-based features provided additional transaction relationship information, they did not outperform the traditional baseline model in the current experiment.

The project demonstrates an end-to-end machine learning workflow involving data preparation, temporal feature engineering, model development, evaluation, and interactive dashboard development.

---

## Dashboard Screenshots

### 1. Overview Dashboard

![Overview Dashboard](screenshots/01-overview.png)

### 2. Fraud Prediction

![Fraud Prediction](screenshots/02-fraud-prediction.png)

### 3. Transaction Analysis

![Transaction Analysis](screenshots/03-transaction-analysis.png)

### 4. Graph Intelligence

![Graph Intelligence](screenshots/04-graph-intelligence.png)

### 5. Model Performance

![Model Performance](screenshots/05-model-performance.png)

---

## Author

**Eswar Barremukala**

GitHub: [EswarBarremukala](https://github.com/EswarBarremukala)

Project Repository: [Graph-Based Financial Fraud Detection](https://github.com/EswarBarremukala/Graph-Based-Financial-Fraud-Detection)

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.