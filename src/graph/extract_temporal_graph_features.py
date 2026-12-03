
import pandas as pd
import sqlite3
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_cleaned.csv"

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "temporal_graph_features.csv"
)

DB_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "temporal_graph_state.sqlite"
)

CHUNK_SIZE = 100000

print("=" * 65)
print("TEMPORAL GRAPH FEATURE EXTRACTION")
print("=" * 65)

# --------------------------------------------------
# START WITH A CLEAN OUTPUT AND DATABASE
# --------------------------------------------------

for path in [OUTPUT_PATH, DB_PATH]:
    if path.exists():
        path.unlink()

# --------------------------------------------------
# CREATE SQLITE DATABASE
# --------------------------------------------------

connection = sqlite3.connect(DB_PATH)
cursor = connection.cursor()

cursor.execute("PRAGMA synchronous=NORMAL")
cursor.execute("PRAGMA temp_store=FILE")
cursor.execute("PRAGMA cache_size=-50000")

cursor.execute("""
CREATE TABLE account_stats (
    account TEXT PRIMARY KEY,
    sender_count INTEGER DEFAULT 0,
    receiver_count INTEGER DEFAULT 0,
    sender_unique_receivers INTEGER DEFAULT 0,
    receiver_unique_senders INTEGER DEFAULT 0,
    sender_total_amount REAL DEFAULT 0,
    receiver_total_amount REAL DEFAULT 0
)
""")

cursor.execute("""
CREATE TABLE sender_receiver (
    sender TEXT,
    receiver TEXT,
    PRIMARY KEY (sender, receiver)
)
""")

# Temporary tables for processing one time step
cursor.execute("""
CREATE TEMP TABLE current_accounts (
    account TEXT PRIMARY KEY
)
""")

cursor.execute("""
CREATE TEMP TABLE current_pairs (
    sender TEXT,
    receiver TEXT,
    PRIMARY KEY (sender, receiver)
)
""")

cursor.execute("""
CREATE TEMP TABLE new_pairs (
    sender TEXT,
    receiver TEXT,
    PRIMARY KEY (sender, receiver)
)
""")

cursor.execute("""
CREATE INDEX idx_new_pairs_receiver
ON new_pairs(receiver)
""")

connection.commit()

# --------------------------------------------------
# PROCESS ONE COMPLETE TIME STEP
# --------------------------------------------------

total_processed = 0
processed_steps = 0
first_output = True


def process_step(group):

    global total_processed
    global processed_steps
    global first_output

    step_value = int(group["step"].iloc[0])

    # ----------------------------------------------
    # 1. Identify accounts in the current step
    # ----------------------------------------------

    accounts = (
        set(group["nameOrig"])
        | set(group["nameDest"])
    )

    cursor.execute("DELETE FROM current_accounts")

    cursor.executemany(
        "INSERT OR IGNORE INTO current_accounts VALUES (?)",
        [(account,) for account in accounts]
    )

    # ----------------------------------------------
    # 2. Retrieve historical account statistics
    # ----------------------------------------------

    cursor.execute("""
        SELECT
            a.account,
            a.sender_count,
            a.receiver_count,
            a.sender_unique_receivers,
            a.receiver_unique_senders,
            a.sender_total_amount,
            a.receiver_total_amount
        FROM account_stats a
        INNER JOIN current_accounts c
        ON a.account = c.account
    """)

    history = {}

    for row in cursor.fetchall():
        history[row[0]] = row[1:]

    # ----------------------------------------------
    # 3. Attach historical features to transactions
    # ----------------------------------------------

    sender_count_map = {
        account: values[0]
        for account, values in history.items()
    }

    receiver_count_map = {
        account: values[1]
        for account, values in history.items()
    }

    sender_unique_map = {
        account: values[2]
        for account, values in history.items()
    }

    receiver_unique_map = {
        account: values[3]
        for account, values in history.items()
    }

    sender_amount_map = {
        account: values[4]
        for account, values in history.items()
    }

    receiver_amount_map = {
        account: values[5]
        for account, values in history.items()
    }

    result = pd.DataFrame({
        "row_id": group["row_id"].values,

        "previous_sender_transaction_count":
            group["nameOrig"].map(sender_count_map).fillna(0),

        "previous_receiver_transaction_count":
            group["nameDest"].map(receiver_count_map).fillna(0),

        "previous_sender_unique_receivers":
            group["nameOrig"].map(sender_unique_map).fillna(0),

        "previous_receiver_unique_senders":
            group["nameDest"].map(receiver_unique_map).fillna(0),

        "previous_sender_total_amount":
            group["nameOrig"].map(sender_amount_map).fillna(0),

        "previous_receiver_total_amount":
            group["nameDest"].map(receiver_amount_map).fillna(0)
    })

    # ----------------------------------------------
    # 4. Save features before updating history
    # ----------------------------------------------

    result.to_csv(
        OUTPUT_PATH,
        mode="w" if first_output else "a",
        header=first_output,
        index=False
    )

    first_output = False

    # ----------------------------------------------
    # 5. Prepare unique sender-receiver relationships
    # ----------------------------------------------

    pairs = (
        group[["nameOrig", "nameDest"]]
        .drop_duplicates()
    )

    cursor.execute("DELETE FROM current_pairs")

    cursor.executemany(
        "INSERT OR IGNORE INTO current_pairs VALUES (?, ?)",
        pairs.itertuples(index=False, name=None)
    )

    cursor.execute("DELETE FROM new_pairs")

    cursor.execute("""
        INSERT INTO new_pairs
        SELECT cp.sender, cp.receiver
        FROM current_pairs cp
        LEFT JOIN sender_receiver sr
        ON cp.sender = sr.sender
        AND cp.receiver = sr.receiver
        WHERE sr.sender IS NULL
    """)

    # ----------------------------------------------
    # 6. Add new account records
    # ----------------------------------------------

    cursor.execute("""
        INSERT OR IGNORE INTO account_stats(account)
        SELECT account FROM current_accounts
    """)

    # ----------------------------------------------
    # 7. Update unique relationship counts
    # ----------------------------------------------

    cursor.execute("""
        UPDATE account_stats
        SET sender_unique_receivers =
            sender_unique_receivers + (
                SELECT COUNT(*)
                FROM new_pairs
                WHERE new_pairs.sender = account_stats.account
            )
        WHERE account IN (
            SELECT sender FROM new_pairs
        )
    """)

    cursor.execute("""
        UPDATE account_stats
        SET receiver_unique_senders =
            receiver_unique_senders + (
                SELECT COUNT(*)
                FROM new_pairs
                WHERE new_pairs.receiver = account_stats.account
            )
        WHERE account IN (
            SELECT receiver FROM new_pairs
        )
    """)

    # Store newly observed relationships
    cursor.execute("""
        INSERT INTO sender_receiver
        SELECT sender, receiver FROM new_pairs
    """)

    # ----------------------------------------------
    # 8. Update sender transaction history
    # ----------------------------------------------

    sender_group = group.groupby("nameOrig").agg(
        count=("amount", "size"),
        amount=("amount", "sum")
    )

    cursor.executemany("""
        INSERT INTO account_stats (
            account, sender_count, sender_total_amount
        )
        VALUES (?, ?, ?)
        ON CONFLICT(account) DO UPDATE SET
            sender_count = sender_count + excluded.sender_count,
            sender_total_amount =
                sender_total_amount + excluded.sender_total_amount
    """, [
        (account, int(row["count"]), float(row["amount"]))
        for account, row in sender_group.iterrows()
    ])

    # ----------------------------------------------
    # 9. Update receiver transaction history
    # ----------------------------------------------

    receiver_group = group.groupby("nameDest").agg(
        count=("amount", "size"),
        amount=("amount", "sum")
    )

    cursor.executemany("""
        INSERT INTO account_stats (
            account, receiver_count, receiver_total_amount
        )
        VALUES (?, ?, ?)
        ON CONFLICT(account) DO UPDATE SET
            receiver_count =
                receiver_count + excluded.receiver_count,
            receiver_total_amount =
                receiver_total_amount + excluded.receiver_total_amount
    """, [
        (account, int(row["count"]), float(row["amount"]))
        for account, row in receiver_group.iterrows()
    ])

    # ----------------------------------------------
    # 10. Commit current time step
    # ----------------------------------------------

    connection.commit()

    total_processed += len(group)
    processed_steps += 1

    if processed_steps % 25 == 0:
        print(
            f"Completed step {step_value} | "
            f"Steps processed: {processed_steps} | "
            f"Transactions: {total_processed}"
        )


# --------------------------------------------------
# READ THE SORTED DATASET IN CHUNKS
# --------------------------------------------------

pending = None
row_offset = 0

try:

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            DATA_PATH,
            usecols=["step", "nameOrig", "nameDest", "amount"],
            chunksize=CHUNK_SIZE
        ),
        start=1
    ):

        chunk.insert(
            0,
            "row_id",
            range(row_offset, row_offset + len(chunk))
        )

        row_offset += len(chunk)

        if pending is not None:
            combined = pd.concat(
                [pending, chunk],
                ignore_index=True
            )
        else:
            combined = chunk

        last_step = combined["step"].iloc[-1]

        pending = None

        # Process complete steps, retain the last step
        # because it may continue in the next chunk.

        for step_value, group in combined.groupby(
            "step",
            sort=False
        ):

            if step_value == last_step:
                pending = group.copy()
            else:
                process_step(group)

        print(
            f"Input chunk {chunk_number} read | "
            f"Rows read: {row_offset}"
        )

    # Process the final pending time step
    if pending is not None and len(pending) > 0:

        process_step(pending)

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("TEMPORAL GRAPH FEATURE EXTRACTION RESULTS")
    print("=" * 65)

    print("Total transactions processed:", total_processed)
    print("Total time steps processed:", processed_steps)

    print("Output file:", OUTPUT_PATH)

    print(
        "Output file size:",
        round(OUTPUT_PATH.stat().st_size / (1024 * 1024), 2),
        "MB"
    )

    print("\nTemporal graph feature extraction completed!")

except Exception:

    connection.close()
    raise

else:

    connection.close()

    # Remove temporary SQLite database after successful extraction
    if DB_PATH.exists():
        DB_PATH.unlink()

    print("Temporary SQLite database cleaned up.")
