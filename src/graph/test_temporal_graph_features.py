
import pandas as pd

print("=" * 60)
print("TEMPORAL GRAPH FEATURE TEST")
print("=" * 60)

# Small example transaction dataset
data = {
    "step": [1, 2, 2, 3, 4],
    "nameOrig": ["A", "A", "B", "A", "B"],
    "nameDest": ["B", "C", "C", "D", "D"],
    "amount": [100, 200, 300, 400, 500]
}

df = pd.DataFrame(data)

# Historical account statistics
sender_count = {}
receiver_count = {}

sender_amount = {}
receiver_amount = {}

sender_receivers = {}
receiver_senders = {}

results = []

# Process one time step at a time
for step, group in df.groupby("step", sort=True):

    print(f"\nProcessing step {step}")

    # Calculate features before updating statistics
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

    # Update statistics only after processing the entire step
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

result = pd.DataFrame(results)

print("\nTEMPORAL GRAPH FEATURES")
print(result.to_string(index=False))

print("\nTemporal graph feature test completed!")
