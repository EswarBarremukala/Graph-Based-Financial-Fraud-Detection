
import streamlit as st
import plotly.express as px
import pandas as pd
import json
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FraudGuard AI | Financial Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==================================================
# LOAD CUSTOM CSS
# ==================================================

css_path = BASE_DIR / "assets" / "style.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )

# ==================================================
# LOAD MODEL EVALUATION REPORT
# ==================================================

report_path = BASE_DIR / "reports" / "final_test_evaluation.json"

if not report_path.exists():
    st.error("Model evaluation report not found.")
    st.stop()

with open(report_path, "r", encoding="utf-8") as file:
    report = json.load(file)

baseline = report["baseline"]
best_f1 = baseline["best_f1"]
test_transactions = (
    best_f1["true_positives"]
    + best_f1["false_negatives"]
    + best_f1["true_negatives"]
    + best_f1["false_positives"]
)

actual_fraud_cases = (
    best_f1["true_positives"]
    + best_f1["false_negatives"]
)
high_recall = baseline["high_recall"]

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("""
        <div style="padding:15px 5px 25px 5px;">
            <div style="font-size:36px;">🛡️</div>
            <h2 style="margin:0;color:#38BDF8;">FRAUDGUARD AI</h2>
            <p style="color:#94A3B8;font-size:11px;letter-spacing:2px;">
                FINANCIAL INTELLIGENCE
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Fraud Prediction",
            "Transaction Analysis",
            "Graph Intelligence",
            "Model Performance"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("""
        <div style="background:#17253A;padding:15px;border-radius:12px;">
            <p style="color:#94A3B8;font-size:11px;">SYSTEM STATUS</p>
            <h4 style="color:#2DD4BF;margin:0;">● MODEL AVAILABLE</h4>
            <p style="font-size:11px;color:#94A3B8;">
                Baseline Temporal Random Forest
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <p style="color:#64748B;font-size:11px;margin-top:30px;">
            FRAUDGUARD AI · PROJECT 1 · VERSION 1.0
        </p>
    """, unsafe_allow_html=True)

# ==================================================
# MAIN HEADER
# ==================================================

col1, col2 = st.columns([4, 1])

with col1:
    st.markdown("""
        <h1 style="font-size:30px;margin-bottom:0;">
            Financial Intelligence Dashboard
        </h1>
        <p style="color:#94A3B8;">
            Monitor transaction behaviour and identify potential fraud.
        </p>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div style="text-align:right;padding-top:12px;">
            <span class="status-online">● SYSTEM ONLINE</span>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==================================================
# METRIC CARD COMPONENT
# ==================================================

def metric_card(label, value, note, accent="#38BDF8"):

    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="color:{accent};">
                {value}
            </div>
            <div class="metric-note">{note}</div>
        </div>
    """, unsafe_allow_html=True)

# ==================================================
# OVERVIEW PAGE
# ==================================================

if page == "Overview":

    st.subheader("Performance Overview")

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
    "Test Transactions",
    f"{test_transactions:,}",
    "Chronological test dataset"
)

    with c2:
        metric_card(
    "Actual Fraud Cases",
    f"{actual_fraud_cases:,}",
    "Ground-truth test labels",
    "#FB7185"
)

    with c3:
        metric_card(
            "Average Precision",
            f"{baseline['average_precision'] * 100:.2f}%",
            "Baseline model",
            "#2DD4BF"
        )

    with c4:
        metric_card(
            "ROC-AUC",
            f"{baseline['roc_auc'] * 100:.2f}%",
            "Baseline model",
            "#A78BFA"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # CHART SECTION

    left, right = st.columns([1.4, 1])

    # MODEL PERFORMANCE CHART

    with left:

        with st.container(border=True):

            st.markdown("### Model Performance")

            chart_data = pd.DataFrame({
                "Metric": ["Precision", "Recall", "F1 Score"],
                "Score": [
                    best_f1["precision"],
                    best_f1["recall"],
                    best_f1["f1"]
                ]
            })

            fig = px.bar(
                chart_data,
                x="Metric",
                y="Score",
                color="Metric",
                text=chart_data["Score"].apply(
                    lambda x: f"{x * 100:.1f}%"
                ),
                color_discrete_sequence=[
                    "#38BDF8",
                    "#2DD4BF",
                    "#A78BFA"
                ]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#121C2E",
                plot_bgcolor="#121C2E",
                showlegend=False,
                yaxis=dict(
                    range=[0, 1],
                    tickformat=".0%"
                ),
                margin=dict(
                    l=10,
                    r=10,
                    t=30,
                    b=10
                ),
                height=330
            )

            fig.update_traces(textposition="outside")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # FRAUD DISTRIBUTION CHART

    with right:

        with st.container(border=True):

            st.markdown("### Fraud Distribution")

            fraud_data = pd.DataFrame({
                "Category": ["Fraud", "Legitimate"],
                "Transactions": [
                    1244,
                    88458 - 1244
                ]
            })

            fig = px.pie(
                fraud_data,
                names="Category",
                values="Transactions",
                hole=0.70,
                color="Category",
                color_discrete_map={
                    "Fraud": "#FB7185",
                    "Legitimate": "#2DD4BF"
                }
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#121C2E",
                plot_bgcolor="#121C2E",
                font_color="#F1F5F9",
                margin=dict(
                    l=10,
                    r=10,
                    t=20,
                    b=10
                ),
                height=330,
                legend=dict(
                    orientation="h",
                    y=-0.1
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # DETECTION STRATEGIES

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Detection Strategy")

    a, b = st.columns(2)

    with a:

        with st.container(border=True):

            st.markdown(
                "<h4 style='color:#38BDF8;'>Balanced F1 Strategy</h4>",
                unsafe_allow_html=True
            )

            st.markdown(
                f"## {best_f1['threshold']:.4f}"
            )

            st.write(
                f"Precision: {best_f1['precision'] * 100:.2f}%"
            )

            st.write(
                f"Recall: {best_f1['recall'] * 100:.2f}%"
            )

            st.write(
                f"F1 Score: {best_f1['f1']:.4f}"
            )

            st.caption(
                f"False positives: {best_f1['false_positives']} | "
                f"False negatives: {best_f1['false_negatives']}"
            )

    with b:

        with st.container(border=True):

            st.markdown(
                "<h4 style='color:#FB7185;'>High Recall Strategy</h4>",
                unsafe_allow_html=True
            )

            st.markdown(
                f"## {high_recall['threshold']:.4f}"
            )

            st.write(
                f"Precision: {high_recall['precision'] * 100:.2f}%"
            )

            st.write(
                f"Recall: {high_recall['recall'] * 100:.2f}%"
            )

            st.write(
                f"F1 Score: {high_recall['f1']:.4f}"
            )

            st.caption(
                f"False positives: {high_recall['false_positives']} | "
                f"False negatives: {high_recall['false_negatives']}"
            )

    st.caption(
        "Metrics are from the chronological test evaluation. "
        "Fraud distribution represents actual test labels, "
        "not live predictions."
    )

# ==================================================
# FRAUD PREDICTION PAGE
# ==================================================


elif page == "Fraud Prediction":

    import joblib

    st.subheader("Transaction Fraud Detection")

    st.markdown(
        "Enter transaction details to evaluate potential fraud risk."
    )

    # LOAD TRAINED MODEL
    model_path = BASE_DIR / "models" / "baseline_temporal_rf.joblib"

    @st.cache_resource
    def load_fraud_model(path):
        return joblib.load(path)

    model = load_fraud_model(str(model_path))

    # THRESHOLD STRATEGY
    st.markdown("### Detection Configuration")

    strategy = st.radio(
        "Select Detection Strategy",
        ["Balanced F1", "High Recall"],
        horizontal=True
    )

    if strategy == "Balanced F1":
        threshold = best_f1["threshold"]
    else:
        threshold = high_recall["threshold"]

    st.caption(f"Classification threshold: {threshold:.4f}")

    st.markdown("---")

    # TRANSACTION INPUT FORM
    st.markdown("### Transaction Information")

    with st.form("fraud_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            step = st.number_input(
                "Transaction Step",
                min_value=1,
                max_value=743,
                value=100,
                help="PaySim time step, from 1 to 743."
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=1000.0,
                step=100.0,
                format="%.2f"
            )

        with col2:

            oldbalanceOrg = st.number_input(
                "Sender Balance Before Transaction",
                min_value=0.0,
                value=5000.0,
                step=100.0,
                format="%.2f"
            )

            oldbalanceDest = st.number_input(
                "Receiver Balance Before Transaction",
                min_value=0.0,
                value=2000.0,
                step=100.0,
                format="%.2f"
            )

        submitted = st.form_submit_button(
            "ANALYZE TRANSACTION",
            use_container_width=True
        )

    # PREDICTION
    if submitted:

        input_data = pd.DataFrame([{
            "step": step,
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "oldbalanceDest": oldbalanceDest
        }])

        try:

            probabilities = model.predict_proba(input_data)[0]

            classes = list(model.named_steps["classifier"].classes_)
            fraud_index = classes.index(1)

            fraud_score = float(probabilities[fraud_index])

            prediction = int(fraud_score >= threshold)

            st.markdown("---")
            st.markdown("### Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Fraud Risk Score",
                    f"{fraud_score * 100:.2f}%"
                )

                st.progress(fraud_score)

            with result_col2:

                if prediction == 1:

                    st.error(
                        "⚠️ POTENTIAL FRAUD DETECTED"
                    )

                    st.markdown(
                        "This transaction has crossed the selected "
                        "fraud detection threshold."
                    )

                else:

                    st.success(
                        "✓ LOW RISK CLASSIFICATION"
                    )

                    st.markdown(
                        "This transaction is below the selected "
                        "fraud detection threshold."
                    )

            st.markdown("### Transaction Summary")

            summary = pd.DataFrame({
                "Feature": [
                    "Transaction Step",
                    "Transaction Type",
                    "Amount",
                    "Sender Previous Balance",
                    "Receiver Previous Balance",
                    "Selected Threshold"
                ],
                "Value": [
                    step,
                    transaction_type,
                    f"{amount:,.2f}",
                    f"{oldbalanceOrg:,.2f}",
                    f"{oldbalanceDest:,.2f}",
                    f"{threshold:.4f}"
                ]
            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "The displayed score is the model's estimated fraud "
                "score, not a calibrated real-world probability. "
                "A model classification is not proof of fraud. "
                "Amounts use simulated PaySim dataset units, not INR."
            )

        except Exception as error:

            st.error(f"Prediction error: {error}")


# ==================================================
# TRANSACTION ANALYSIS PAGE
# ==================================================


elif page == "Transaction Analysis":

    import joblib
    from sklearn.metrics import (
        confusion_matrix,
        classification_report
    )

    st.subheader("Bulk Transaction Fraud Analysis")

    st.markdown(
        "Upload transaction records to identify suspicious activity "
        "using the trained Random Forest model."
    )

    # LOAD MODEL
    model_path = BASE_DIR / "models" / "baseline_temporal_rf.joblib"

    @st.cache_resource
    def load_bulk_model(path):
        return joblib.load(path)

    model = load_bulk_model(str(model_path))

    # DETECTION CONFIGURATION
    strategy = st.radio(
        "Detection Strategy",
        ["Balanced F1", "High Recall"],
        horizontal=True,
        key="bulk_strategy"
    )

    threshold = (
        best_f1["threshold"]
        if strategy == "Balanced F1"
        else high_recall["threshold"]
    )

    st.caption(f"Selected threshold: {threshold:.4f}")

    st.markdown("---")

    # FILE UPLOAD
    st.markdown("### Upload Transaction Dataset")

    uploaded_file = st.file_uploader(
        "Choose a transaction CSV file",
        type=["csv"]
    )

    st.caption(
        "Required columns: step, type, amount, oldbalanceOrg, "
        "oldbalanceDest. An optional isFraud column allows "
        "comparison with actual labels."
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.markdown("### Dataset Preview")

            st.write(
                f"Total transactions uploaded: {len(df):,}"
            )

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            required_columns = [
                "step",
                "type",
                "amount",
                "oldbalanceOrg",
                "oldbalanceDest"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                st.markdown("---")

                if st.button(
                    "ANALYZE ALL TRANSACTIONS",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Analyzing transactions..."
                    ):

                        input_df = df[required_columns].copy()

                        # VALIDATE NUMERIC FEATURES
                        numeric_columns = [
                            "step",
                            "amount",
                            "oldbalanceOrg",
                            "oldbalanceDest"
                        ]

                        for col in numeric_columns:
                            input_df[col] = pd.to_numeric(
                                input_df[col],
                                errors="coerce"
                            )

                        if input_df.isnull().any().any():

                            st.error(
                                "Invalid or missing values found "
                                "in the required model inputs."
                            )

                            st.stop()

                        if (input_df[numeric_columns] < 0).any().any():

                            st.error(
                                "Negative numeric values are not "
                                "accepted for these model inputs."
                            )

                            st.stop()

                        valid_types = [
                            "PAYMENT",
                            "TRANSFER",
                            "CASH_OUT",
                            "CASH_IN",
                            "DEBIT"
                        ]

                        if not input_df["type"].isin(valid_types).all():

                            st.error(
                                "Unknown transaction type detected."
                            )

                            st.stop()

                        # MODEL PREDICTION
                        probabilities = model.predict_proba(
                            input_df
                        )

                        classes = list(
                            model.named_steps["classifier"].classes_
                        )

                        fraud_index = classes.index(1)

                        fraud_scores = probabilities[:, fraud_index]

                        predictions = (
                            fraud_scores >= threshold
                        ).astype(int)

                        # RESULT DATAFRAME
                        results = df.copy()

                        results["fraud_score"] = fraud_scores
                        results["predicted_fraud"] = predictions

                        results["risk_level"] = [
                            "HIGH RISK" if score >= threshold
                            else "LOW RISK"
                            for score in fraud_scores
                        ]

                        # KPI CARDS
                        total = len(results)
                        fraud_count = int(predictions.sum())
                        legitimate_count = total - fraud_count

                        st.session_state["bulk_results"] = results

                # DISPLAY SAVED RESULTS
                if "bulk_results" in st.session_state:

                    results = st.session_state["bulk_results"]

                    total = len(results)
                    fraud_count = int(
                        results["predicted_fraud"].sum()
                    )
                    legitimate_count = total - fraud_count

                    st.markdown("---")
                    st.markdown("### Analysis Results")

                    c1, c2, c3 = st.columns(3)

                    with c1:
                        metric_card(
                            "Total Analyzed",
                            f"{total:,}",
                            "Transactions processed"
                        )

                    with c2:
                        metric_card(
                            "Potential Fraud",
                            f"{fraud_count:,}",
                            "Flagged by model",
                            "#FB7185"
                        )

                    with c3:
                        metric_card(
                            "Low Risk",
                            f"{legitimate_count:,}",
                            "Below selected threshold",
                            "#2DD4BF"
                        )

                    # CHART
                    left, right = st.columns(2)

                    with left:

                        chart_data = pd.DataFrame({
                            "Category": [
                                "Potential Fraud",
                                "Low Risk"
                            ],
                            "Transactions": [
                                fraud_count,
                                legitimate_count
                            ]
                        })

                        fig = px.pie(
                            chart_data,
                            names="Category",
                            values="Transactions",
                            hole=0.65,
                            color="Category",
                            color_discrete_map={
                                "Potential Fraud": "#FB7185",
                                "Low Risk": "#2DD4BF"
                            }
                        )

                        fig.update_layout(
                            template="plotly_dark",
                            paper_bgcolor="#121C2E",
                            plot_bgcolor="#121C2E",
                            height=350
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    with right:

                        st.markdown("### Filter Transactions")

                        filter_option = st.selectbox(
                            "Select risk category",
                            [
                                "All Transactions",
                                "Potential Fraud",
                                "Low Risk"
                            ],
                            key="bulk_filter"
                        )

                        if filter_option == "Potential Fraud":
                            filtered = results[
                                results["predicted_fraud"] == 1
                            ]

                        elif filter_option == "Low Risk":
                            filtered = results[
                                results["predicted_fraud"] == 0
                            ]

                        else:
                            filtered = results

                        st.metric(
                            "Filtered Transactions",
                            f"{len(filtered):,}"
                        )

                        st.dataframe(
                            filtered.head(100),
                            use_container_width=True,
                            hide_index=True
                        )

                    # ACTUAL LABEL COMPARISON
                    if "isFraud" in results.columns:

                        st.markdown("---")
                        st.markdown(
                            "### Evaluation Against Actual Labels"
                        )

                        actual = results["isFraud"]

                        if (
                            actual.notna().all()
                            and actual.isin([0, 1]).all()
                        ):

                            actual = actual.astype(int)

                            cm = confusion_matrix(
                                actual,
                                results["predicted_fraud"],
                                labels=[0, 1]
                            )

                            st.write("Confusion Matrix")

                            cm_df = pd.DataFrame(
                                cm,
                                index=[
                                    "Actual Legitimate",
                                    "Actual Fraud"
                                ],
                                columns=[
                                    "Predicted Legitimate",
                                    "Predicted Fraud"
                                ]
                            )

                            st.dataframe(
                                cm_df,
                                use_container_width=True
                            )

                            st.text(
                                classification_report(
                                    actual,
                                    results["predicted_fraud"],
                                    zero_division=0
                                )
                            )

                        else:

                            st.warning(
                                "Actual labels must contain only 0 and 1."
                            )

                    # DOWNLOAD
                    st.markdown("---")

                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "DOWNLOAD PREDICTION REPORT",
                        data=csv_data,
                        file_name="fraudguard_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(
                f"Unable to analyze the uploaded dataset: {error}"
            )


# ==================================================
# GRAPH INTELLIGENCE PAGE
# ==================================================


elif page == "Graph Intelligence":

    import networkx as nx
    import plotly.graph_objects as go

    st.subheader("Transaction Network Intelligence")

    st.markdown(
        "Explore account relationships and historical "
        "fraud-labelled transaction connections."
    )

    # LOAD A CONTROLLED DATASET SAMPLE
    graph_data_path = (
        BASE_DIR / "data" / "processed" / "paysim_cleaned.csv"
    )

    @st.cache_data(show_spinner=False)
    def load_graph_sample(path):

        columns = [
            "step",
            "type",
            "amount",
            "nameOrig",
            "nameDest",
            "isFraud"
        ]

        return pd.read_csv(
            path,
            usecols=columns,
            nrows=100000
        )

    with st.spinner("Loading transaction network sample..."):
        graph_df = load_graph_sample(str(graph_data_path))

    # SELECT FRAUD TRANSACTIONS
    fraud_df = graph_df[
        graph_df["isFraud"] == 1
    ].head(30).copy()

    if fraud_df.empty:

        st.warning(
            "No fraud-labelled transactions found in this sample."
        )
        st.stop()

    # IDENTIFY ACCOUNTS INVOLVED IN HISTORICAL FRAUD
    suspicious_accounts = set(
        fraud_df["nameOrig"].tolist()
        + fraud_df["nameDest"].tolist()
    )

    # FIND TRANSACTIONS CONNECTED TO THOSE ACCOUNTS
    related_df = graph_df[
        graph_df["nameOrig"].isin(suspicious_accounts)
        | graph_df["nameDest"].isin(suspicious_accounts)
    ].copy()

    # INCLUDE FRAUD TRANSACTIONS AND RELATED TRANSACTIONS
    network_df = pd.concat(
        [fraud_df, related_df],
        ignore_index=True
    ).drop_duplicates()

    network_df = network_df.head(250)

    # BUILD NETWORK
    G = nx.MultiDiGraph()

    for _, row in network_df.iterrows():

        sender = row["nameOrig"]
        receiver = row["nameDest"]

        G.add_node(sender)
        G.add_node(receiver)

        G.add_edge(
            sender,
            receiver,
            amount=float(row["amount"]),
            transaction_type=str(row["type"]),
            isFraud=int(row["isFraud"]),
            step=int(row["step"])
        )

    # NETWORK METRICS
    total_nodes = G.number_of_nodes()
    total_edges = G.number_of_edges()

    fraud_edges = sum(
        data["isFraud"]
        for _, _, data in G.edges(data=True)
    )

    other_edges = total_edges - fraud_edges

    st.markdown("### Network Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Accounts",
            f"{total_nodes:,}",
            "Unique network nodes"
        )

    with c2:
        metric_card(
            "Connections",
            f"{total_edges:,}",
            "Transaction edges"
        )

    with c3:
        metric_card(
            "Fraud-labelled",
            f"{fraud_edges:,}",
            "Historical fraud edges",
            "#FB7185"
        )

    with c4:
        metric_card(
            "Other Transactions",
            f"{other_edges:,}",
            "Related transaction edges",
            "#2DD4BF"
        )

    # GRAPH LAYOUT
    st.markdown("---")
    st.markdown("### Interactive Account Network")

    positions = nx.spring_layout(
        G,
        seed=42,
        k=0.8,
        iterations=40
    )

    # NORMAL TRANSACTION EDGES
    normal_x = []
    normal_y = []

    # FRAUD TRANSACTION EDGES
    fraud_x = []
    fraud_y = []

    for sender, receiver, data in G.edges(data=True):

        x0, y0 = positions[sender]
        x1, y1 = positions[receiver]

        if data["isFraud"] == 1:

            fraud_x.extend([x0, x1, None])
            fraud_y.extend([y0, y1, None])

        else:

            normal_x.extend([x0, x1, None])
            normal_y.extend([y0, y1, None])

    fig = go.Figure()

    # NORMAL EDGES
    fig.add_trace(
        go.Scatter(
            x=normal_x,
            y=normal_y,
            mode="lines",
            line=dict(
                width=1,
                color="rgba(56,189,248,0.30)"
            ),
            name="Other Transactions",
            hoverinfo="skip"
        )
    )

    # FRAUD EDGES
    fig.add_trace(
        go.Scatter(
            x=fraud_x,
            y=fraud_y,
            mode="lines",
            line=dict(
                width=2,
                color="#FB7185"
            ),
            name="Fraud-labelled Transactions",
            hoverinfo="skip"
        )
    )

    # NODE INFORMATION
    node_x = []
    node_y = []
    node_colors = []
    node_sizes = []
    node_hover = []

    for node in G.nodes():

        x, y = positions[node]

        node_x.append(x)
        node_y.append(y)

        degree = G.degree(node)

        is_suspicious = node in suspicious_accounts

        node_colors.append(
            "#FB7185" if is_suspicious else "#2DD4BF"
        )

        node_sizes.append(
            min(12 + degree * 2, 30)
        )

        node_hover.append(
            f"Account: {node}<br>"
            f"Connections: {degree}<br>"
            f"Historical fraud involvement: "
            f"{'Yes' if is_suspicious else 'No'}"
        )

    # ACCOUNT NODES
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(
                    width=1,
                    color="#FFFFFF"
                ),
                opacity=0.95
            ),
            text=node_hover,
            hoverinfo="text",
            name="Accounts"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        height=650,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(
            orientation="h",
            y=1.05,
            x=0
        ),
        xaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            visible=False,
            showgrid=False,
            zeroline=False
        ),
        hovermode="closest"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # GRAPH LEGEND
    st.markdown("### Network Legend")

    legend1, legend2, legend3 = st.columns(3)

    with legend1:
        st.markdown("🔴 **Red:** Historically fraud-involved accounts")

    with legend2:
        st.markdown("🟢 **Teal:** Other connected accounts")

    with legend3:
        st.markdown("🔴 **Red edge:** Fraud-labelled transaction")


    # ACCOUNT INVESTIGATION
    st.markdown("---")
    st.markdown("### 🔎 Account Investigation")

    account_options = sorted(G.nodes())

    selected_account = st.selectbox(
        "Search and select an account ID",
        account_options,
        index=None,
        placeholder="Choose an account to investigate...",
        key="investigation_account"
    )

    if selected_account:

        outgoing = network_df[
            network_df["nameOrig"] == selected_account
        ].copy()

        incoming = network_df[
            network_df["nameDest"] == selected_account
        ].copy()

        incoming_count = len(incoming)
        outgoing_count = len(outgoing)

        incoming_amount = float(incoming["amount"].sum())
        outgoing_amount = float(outgoing["amount"].sum())

        account_has_fraud = (
            selected_account in suspicious_accounts
        )

        st.markdown(f"#### Account: `{selected_account}`")

        if account_has_fraud:
            st.error(
                "This account is involved in at least one "
                "historically fraud-labelled transaction."
            )
        else:
            st.success(
                "No historical fraud-labelled transaction "
                "involvement found in this network sample."
            )

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            metric_card(
                "Incoming Transactions",
                f"{incoming_count:,}",
                "Transactions received"
            )

        with m2:
            metric_card(
                "Outgoing Transactions",
                f"{outgoing_count:,}",
                "Transactions sent"
            )

        with m3:
            metric_card(
                "Incoming Amount",
                f"{incoming_amount:,.2f}",
                "Simulated dataset units",
                "#2DD4BF"
            )

        with m4:
            metric_card(
                "Outgoing Amount",
                f"{outgoing_amount:,.2f}",
                "Simulated dataset units",
                "#A78BFA"
            )

        # COMBINE ACCOUNT TRANSACTION HISTORY
        account_history = pd.concat([
            incoming.assign(direction="INCOMING"),
            outgoing.assign(direction="OUTGOING")
        ], ignore_index=True)

        account_history = account_history.drop_duplicates()

        if not account_history.empty:

            account_history["fraud_status"] = (
                account_history["isFraud"]
                .map({
                    0: "Other",
                    1: "Fraud-labelled"
                })
            )

            st.markdown("#### Connected Account Transactions")

            display_history = account_history[
                [
                    "step",
                    "direction",
                    "type",
                    "nameOrig",
                    "nameDest",
                    "amount",
                    "fraud_status"
                ]
            ].sort_values("step", ascending=False)

            st.dataframe(
                display_history,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "DOWNLOAD ACCOUNT HISTORY",
                data=display_history.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=f"{selected_account}_history.csv",
                mime="text/csv",
                key="download_account_history"
            )

        else:

            st.info("No transactions found for this account.")

    # FRAUD TRANSACTION DETAILS
    st.markdown("---")
    st.markdown("### Historical Fraud Transactions")

    display_fraud = fraud_df[
        [
            "step",
            "type",
            "nameOrig",
            "nameDest",
            "amount"
        ]
    ].copy()

    st.dataframe(
        display_fraud,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "DOWNLOAD FRAUD TRANSACTIONS",
        data=display_fraud.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="historical_fraud_transactions.csv",
        mime="text/csv"
    )

    st.caption(
        "Network built from the first 100,000 rows of the cleaned "
        "PaySim dataset. The visualization includes up to 30 "
        "fraud-labelled seed transactions and 250 related edges. "
        "Red accounts indicate historical fraud involvement, "
        "not independently predicted suspicious accounts. "
        "PaySim amounts are simulated units, not INR."
    )


# ==================================================
# MODEL PERFORMANCE PAGE
# ==================================================


elif page == "Model Performance":

    import plotly.graph_objects as go

    st.subheader("Model Evaluation & Analytics")

    st.markdown(
        "Compare model performance, investigate classification "
        "errors and understand the contribution of graph features."
    )

    # ----------------------------------------------
    # LOAD EXPERIMENT REPORTS
    # ----------------------------------------------

    receiver_path = (
        BASE_DIR / "reports" / "receiver_graph_test_evaluation.json"
    )

    importance_path = (
        BASE_DIR / "reports" / "graph_feature_importance.csv"
    )

    if not receiver_path.exists():
        st.error("Receiver graph evaluation report not found.")
        st.stop()

    if not importance_path.exists():
        st.error("Graph feature importance report not found.")
        st.stop()

    with open(receiver_path, "r", encoding="utf-8") as file:
        receiver_report = json.load(file)

    baseline_report = report["baseline"]
    graph_report = report["graph_enhanced"]

    receiver_best = receiver_report["best_f1_threshold"]
    receiver_high = receiver_report["high_recall_threshold"]

    # ----------------------------------------------
    # MODEL METRICS
    # ----------------------------------------------

    models = {
        "Baseline Random Forest": {
            "ap": baseline_report["average_precision"],
            "roc": baseline_report["roc_auc"],
            "best": baseline_report["best_f1"],
            "high": baseline_report["high_recall"]
        },
        "Receiver Graph Random Forest": {
            "ap": receiver_report["average_precision"],
            "roc": receiver_report["roc_auc"],
            "best": receiver_best,
            "high": receiver_high
        },
        "Full Graph Random Forest": {
            "ap": graph_report["average_precision"],
            "roc": graph_report["roc_auc"],
            "best": graph_report["best_f1"],
            "high": graph_report["high_recall"]
        }
    }

    # ----------------------------------------------
    # WINNING MODEL KPIs
    # ----------------------------------------------

    st.markdown("### Best Overall Model")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Average Precision",
            f"{baseline_report['average_precision']:.4f}",
            "Baseline Random Forest",
            "#38BDF8"
        )

    with c2:
        metric_card(
            "ROC-AUC",
            f"{baseline_report['roc_auc']:.4f}",
            "Baseline Random Forest",
            "#2DD4BF"
        )

    with c3:
        metric_card(
            "Precision",
            f"{baseline_report['best_f1']['precision'] * 100:.2f}%",
            "Best F1 threshold",
            "#A78BFA"
        )

    with c4:
        metric_card(
            "Recall",
            f"{baseline_report['best_f1']['recall'] * 100:.2f}%",
            "Best F1 threshold",
            "#FB7185"
        )

    st.markdown("---")

    # ----------------------------------------------
    # THREE MODEL COMPARISON
    # ----------------------------------------------

    st.markdown("### Three-Model Performance Comparison")

    comparison_rows = []

    for name, values in models.items():

        comparison_rows.append({
            "Model": name,
            "Average Precision": values["ap"],
            "ROC-AUC": values["roc"],
            "Precision": values["best"]["precision"],
            "Recall": values["best"]["recall"],
            "F1 Score": values["best"]["f1"]
        })

    comparison_df = pd.DataFrame(comparison_rows)

    metric_choice = st.selectbox(
        "Choose comparison metric",
        [
            "Average Precision",
            "ROC-AUC",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        key="model_comparison_metric"
    )

    fig = px.bar(
        comparison_df,
        x="Model",
        y=metric_choice,
        color="Model",
        text=comparison_df[metric_choice].apply(
            lambda value: f"{value:.4f}"
        ),
        color_discrete_sequence=[
            "#38BDF8",
            "#2DD4BF",
            "#A78BFA"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121C2E",
        plot_bgcolor="#121C2E",
        showlegend=False,
        yaxis=dict(range=[0, 1]),
        height=400,
        margin=dict(l=15, r=15, t=35, b=15)
    )

    fig.update_traces(textposition="outside")

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        comparison_df.style.format({
            "Average Precision": "{:.4f}",
            "ROC-AUC": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # ----------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------

    st.markdown("### Confusion Matrix Analysis")

    selected_model = st.selectbox(
        "Select model",
        list(models.keys()),
        key="confusion_model"
    )

    selected_results = models[selected_model]["best"]

    tn = selected_results["true_negatives"]
    fp = selected_results["false_positives"]
    fn = selected_results["false_negatives"]
    tp = selected_results["true_positives"]

    confusion = [
        [tn, fp],
        [fn, tp]
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=confusion,
            x=["Predicted Legitimate", "Predicted Fraud"],
            y=["Actual Legitimate", "Actual Fraud"],
            text=[
                [f"{tn:,}", f"{fp:,}"],
                [f"{fn:,}", f"{tp:,}"]
            ],
            texttemplate="%{text}",
            textfont=dict(size=19),
            colorscale=[
                [0, "#17253A"],
                [0.5, "#0284C7"],
                [1, "#2DD4BF"]
            ],
            showscale=True
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121C2E",
        plot_bgcolor="#121C2E",
        height=400,
        margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------
    # NORMALIZED CONFUSION MATRIX
    # ----------------------------------------------

    st.markdown("#### Normalized Confusion Matrix")
    st.caption(
        "Percentages are calculated separately for each actual class."
    )

    legitimate_total = tn + fp
    fraud_total = fn + tp

    normalized_values = [
        [
            tn / legitimate_total if legitimate_total else 0,
            fp / legitimate_total if legitimate_total else 0
        ],
        [
            fn / fraud_total if fraud_total else 0,
            tp / fraud_total if fraud_total else 0
        ]
    ]

    normalized_text = [
        [
            f"{normalized_values[0][0]:.2%}",
            f"{normalized_values[0][1]:.2%}"
        ],
        [
            f"{normalized_values[1][0]:.2%}",
            f"{normalized_values[1][1]:.2%}"
        ]
    ]

    normalized_fig = go.Figure(
        data=go.Heatmap(
            z=normalized_values,
            x=["Predicted Legitimate", "Predicted Fraud"],
            y=["Actual Legitimate", "Actual Fraud"],
            text=normalized_text,
            texttemplate="%{text}",
            textfont=dict(size=20),
            colorscale=[
                [0, "#17253A"],
                [0.5, "#0284C7"],
                [1, "#2DD4BF"]
            ],
            zmin=0,
            zmax=1,
            colorbar=dict(
                title="Percentage",
                tickformat=".0%"
            )
        )
    )

    normalized_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121C2E",
        plot_bgcolor="#121C2E",
        height=400,
        margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(
        normalized_fig,
        use_container_width=True
    )


    cm1, cm2, cm3, cm4 = st.columns(4)

    with cm1:
        st.metric("True Negatives", f"{tn:,}")

    with cm2:
        st.metric("False Positives", f"{fp:,}")

    with cm3:
        st.metric("False Negatives", f"{fn:,}")

    with cm4:
        st.metric("True Positives", f"{tp:,}")

    st.markdown("---")

    # ----------------------------------------------
    # THRESHOLD STRATEGY COMPARISON
    # ----------------------------------------------

    st.markdown("### Detection Threshold Analysis")

    strategy_rows = []

    for model_name, values in models.items():

        for strategy_name, result in [
            ("Balanced F1", values["best"]),
            ("High Recall", values["high"])
        ]:

            strategy_rows.append({
                "Model": model_name,
                "Strategy": strategy_name,
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1 Score": result["f1"],
                "Threshold": result["threshold"]
            })

    strategy_df = pd.DataFrame(strategy_rows)

    strategy_metric = st.selectbox(
        "Select threshold metric",
        ["Precision", "Recall", "F1 Score"],
        key="threshold_metric"
    )

    fig = px.bar(
        strategy_df,
        x="Model",
        y=strategy_metric,
        color="Strategy",
        barmode="group",
        color_discrete_map={
            "Balanced F1": "#38BDF8",
            "High Recall": "#FB7185"
        },
        text_auto=".3f"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121C2E",
        plot_bgcolor="#121C2E",
        yaxis=dict(range=[0, 1]),
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        strategy_df.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "Threshold": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # ----------------------------------------------
    # GRAPH FEATURE IMPORTANCE
    # ----------------------------------------------

    st.markdown("### Graph Feature Importance")

    importance_df = pd.read_csv(importance_path)

    if importance_df.shape[1] < 2:

        st.warning(
            "Feature importance report must contain "
            "feature names and importance values."
        )

    else:

        importance_df = importance_df.iloc[:, :2].copy()

        importance_df.columns = [
            "Feature",
            "Importance"
        ]

        importance_df["Importance"] = pd.to_numeric(
            importance_df["Importance"],
            errors="coerce"
        )

        importance_df = importance_df.dropna()

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=True
        ).tail(12)

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=[
                "#17253A",
                "#0284C7",
                "#2DD4BF"
            ],
            text_auto=".4f"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#121C2E",
            plot_bgcolor="#121C2E",
            height=500,
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=30, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ----------------------------------------------
    # FINAL MODEL CONCLUSION
    # ----------------------------------------------

    st.markdown("### Experiment Conclusion")

    st.success(
        "Baseline Random Forest achieved the strongest overall "
        "Average Precision and F1 score among the three evaluated models."
    )

    st.write(
        "Graph-enhanced and receiver-only models were also evaluated. "
        "The engineered graph features did not improve overall "
        "performance in these experiments."
    )

    st.warning(
        "The chronological test set was used to compare the three "
        "candidate models. These results should be treated as "
        "comparative experimental results, not as a completely "
        "untouched final estimate after model selection."
    )

    st.caption(
        "Feature importance represents Random Forest split importance, "
        "not causal influence. Thresholds were selected using validation "
        "data. Fraud scores are not necessarily calibrated probabilities."
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
    <div style="text-align:center;color:#64748B;font-size:11px;">
        FRAUDGUARD AI | GRAPH-BASED FINANCIAL FRAUD DETECTION
        <br>
        Built with Python · Streamlit · Scikit-learn · Plotly · NetworkX
    </div>
""", unsafe_allow_html=True)
