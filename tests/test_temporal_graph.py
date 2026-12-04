
import pandas as pd


def extract_temporal_features(df):
    """Generate historical transaction features without same-step leakage."""

    sender_count = {}
    receiver_count = {}

    sender_amount = {}
    receiver_amount = {}

    sender_receivers = {}
    receiver_senders = {}

    results = []

    for step, group in df.groupby("step", sort=True):

        # Calculate features using previous steps only
        for _, row in group.iterrows():

            sender = row["nameOrig"]
            receiver = row["nameDest"]

            results.append({
                "step": step,
                "sender": sender,
                "receiver": receiver,
                "previous_sender_count": sender_count.get(sender, 0),
                "previous_receiver_count": receiver_count.get(receiver, 0),
                "previous_unique_receivers": len(
                    sender_receivers.get(sender, set())
                ),
                "previous_unique_senders": len(
                    receiver_senders.get(receiver, set())
                ),
                "previous_sender_amount": sender_amount.get(sender, 0),
                "previous_receiver_amount": receiver_amount.get(receiver, 0)
            })

        # Update statistics after the entire step is processed
        for _, row in group.iterrows():

            sender = row["nameOrig"]
            receiver = row["nameDest"]
            amount = row["amount"]

            sender_count[sender] = sender_count.get(sender, 0) + 1
            receiver_count[receiver] = receiver_count.get(receiver, 0) + 1

            sender_amount[sender] = sender_amount.get(sender, 0) + amount
            receiver_amount[receiver] = receiver_amount.get(receiver, 0) + amount

            sender_receivers.setdefault(sender, set()).add(receiver)
            receiver_senders.setdefault(receiver, set()).add(sender)

    return pd.DataFrame(results)


def sample_transactions():
    return pd.DataFrame({
        "step": [1, 2, 2, 3, 4],
        "nameOrig": ["A", "A", "B", "A", "B"],
        "nameDest": ["B", "C", "C", "D", "D"],
        "amount": [100, 200, 300, 400, 500]
    })


def test_first_step_features_are_zero():
    result = extract_temporal_features(sample_transactions())

    first = result[result["step"] == 1].iloc[0]

    assert first["previous_sender_count"] == 0
    assert first["previous_receiver_count"] == 0
    assert first["previous_unique_receivers"] == 0
    assert first["previous_unique_senders"] == 0
    assert first["previous_sender_amount"] == 0
    assert first["previous_receiver_amount"] == 0


def test_sender_historical_features():
    result = extract_temporal_features(sample_transactions())

    row = result[(result["step"] == 2) &
                 (result["sender"] == "A")].iloc[0]

    assert row["previous_sender_count"] == 1
    assert row["previous_unique_receivers"] == 1
    assert row["previous_sender_amount"] == 100


def test_receiver_historical_features():
    result = extract_temporal_features(sample_transactions())

    row = result[(result["step"] == 3) &
                 (result["receiver"] == "D")].iloc[0]

    assert row["previous_receiver_count"] == 0
    assert row["previous_unique_senders"] == 0
    assert row["previous_receiver_amount"] == 0


def test_same_step_transactions_do_not_influence_each_other():
    result = extract_temporal_features(sample_transactions())

    row = result[(result["step"] == 2) &
                 (result["sender"] == "B")].iloc[0]

    # Step 2 transaction from A to C must not affect B's history.
    assert row["previous_receiver_count"] == 0
    assert row["previous_receiver_amount"] == 0


def test_future_transactions_do_not_change_past_features():
    original = sample_transactions()

    extended = pd.concat([
        original,
        pd.DataFrame({
            "step": [5],
            "nameOrig": ["A"],
            "nameDest": ["E"],
            "amount": [9999]
        })
    ], ignore_index=True)

    original_result = extract_temporal_features(original)
    extended_result = extract_temporal_features(extended)

    columns = [
        "previous_sender_count",
        "previous_receiver_count",
        "previous_unique_receivers",
        "previous_unique_senders",
        "previous_sender_amount",
        "previous_receiver_amount"
    ]

    pd.testing.assert_frame_equal(
        original_result[columns],
        extended_result.iloc[:len(original_result)][columns]
    )
