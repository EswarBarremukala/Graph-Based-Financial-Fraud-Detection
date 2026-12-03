
# Graph-Based Financial Fraud Detection
## Temporal Model Experiment Results

### 1. Objective

The objective was to investigate whether historical transaction-network
features improve financial fraud detection compared with a traditional
Random Forest model.

Three models were evaluated:

1. Baseline Random Forest
2. Receiver Graph Random Forest
3. Full Graph Random Forest

### 2. Dataset

Dataset: PaySim Financial Transactions (Simulated)

- Total transactions: 6,362,620
- Legitimate transactions: 6,354,407
- Fraudulent transactions: 8,213
- Original fraud prevalence: approximately 0.1291%
- Number of transaction time steps: 743

PaySim is a simulated dataset. Its amounts should not be interpreted
as actual Indian Rupees or real-world financial transactions.

### 3. Data Preparation

A chronological split was used:

- Training: Steps 1–520
- Validation: Steps 521–632
- Testing: Steps 633–743

The training sample retained all 5,781 fraud cases and sampled
2% of legitimate transactions.

Training sample:
- Legitimate: 121,520
- Fraudulent: 5,781
- Total: 127,301

Validation and test datasets retained their natural class distributions.

Post-transaction balance fields, system-generated fraud flags,
and account identifiers were excluded from model features.

### 4. Temporal Graph Features

Six historical graph features were engineered:

1. Previous sender transaction count
2. Previous receiver transaction count
3. Previous sender unique receivers
4. Previous receiver unique senders
5. Previous sender total transaction amount
6. Previous receiver total transaction amount

Only transactions from earlier time steps were used.

All transactions within the same time step received features based
on history before that step. Graph history was updated after the
entire time step was processed.

### 5. Model Configuration

All three models used RandomForestClassifier with:

- n_estimators = 120
- max_depth = 16
- min_samples_leaf = 2
- class_weight = balanced_subsample
- random_state = 42

The models were trained using the same training sample and
chronological validation strategy.

### 6. Final Test Results

| Metric | Baseline | Receiver Graph | Full Graph |
|---|---:|---:|---:|
| Average Precision | 0.9149 | 0.8881 | 0.8762 |
| ROC-AUC | 0.9978 | 0.9964 | 0.9955 |
| Best F1 | 0.8270 | 0.8257 | 0.8215 |
| Best F1 Precision | 96.67% | 96.15% | 96.02% |
| Best F1 Recall | 72.27% | 72.35% | 71.78% |
| High Recall Precision | 53.10% | 38.17% | 34.92% |
| High Recall | 94.29% | 94.45% | 93.89% |

### 7. Selected Model

The Baseline Random Forest was selected as the current best
performing model.

It achieved:

- Average Precision: 0.9149
- ROC-AUC: 0.9978
- Best F1 Score: 0.8270

The graph-enhanced models did not outperform the baseline in
this experiment.

### 8. Classification Threshold Strategies

Two operating strategies were evaluated.

#### Strategy A: Balanced F1

Threshold: 0.9357

- Precision: 96.67%
- Recall: 72.27%
- F1 Score: 0.8270
- False positives: 31
- False negatives: 345

This strategy produces fewer false alerts but misses more fraud cases.

#### Strategy B: High Recall

Threshold: 0.6284

- Precision: 53.10%
- Recall: 94.29%
- F1 Score: 0.6794
- False positives: 1,036
- False negatives: 71

This strategy detects more fraudulent transactions but generates
more false alerts.

The appropriate strategy depends on the available fraud-review
capacity and the cost of missed fraud.

### 9. Important Limitations

1. PaySim is a simulated dataset and may not represent every
   characteristic of real financial institutions.
2. Training data was downsampled, changing the fraud prevalence.
3. Predicted probabilities may therefore require calibration before
   production use.
4. Fraud prevalence changes substantially across chronological periods.
5. The graph features tested did not improve the current Random
   Forest configuration.
6. The experiment uses engineered graph features, not a Graph
   Neural Network.
7. The test set was used to compare the three candidate models.
   Further model selection should use training and validation data,
   or a new untouched test period.

### 10. Conclusion

This experiment established a reproducible baseline for
financial fraud detection using Random Forest.

Temporal graph feature engineering was investigated through
receiver-only and full graph-enhanced models.

The baseline model achieved the strongest overall test performance.
The graph experiments remain useful for understanding historical
transaction relationships and identifying opportunities for future
model development.

The next development stage is to build an application that can
load the selected model, evaluate transactions, display fraud
probabilities, and visualize suspicious activity.
