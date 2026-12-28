import sqlite3
import pandas as pd
import numpy as np

from preprocessing import load_data, clean_data

# 1. DATABASE CONNECTION
# 1.1. Define the database path

DATABASE_PATH = "marketing.db"


# 1.2. Establish the database connection

def connect_database():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("PRAGMA foreign_keys = ON")

    return connection

# 2. TABLE CREATION
def create_tables(connection):

    connection.executescript("""

        -- 2.1. Customers

        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY
        );


        -- 2.2. Customer demographics

        CREATE TABLE IF NOT EXISTS customer_demographics (
            customer_id INTEGER PRIMARY KEY,
            age_range TEXT NOT NULL,
            marital_status TEXT NOT NULL,
            rented INTEGER NOT NULL CHECK (rented IN (0, 1)),
            family_size TEXT NOT NULL,
            no_of_children TEXT NOT NULL,
            income_bracket INTEGER NOT NULL,

            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id)
        );


        -- 2.3. Campaigns

        CREATE TABLE IF NOT EXISTS campaigns (
            campaign_id INTEGER PRIMARY KEY,
            campaign_type TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,

            CHECK (end_date >= start_date)
        );


        -- 2.4. Coupons

        CREATE TABLE IF NOT EXISTS coupons (
            coupon_id INTEGER PRIMARY KEY
        );


        -- 2.5. Items

        CREATE TABLE IF NOT EXISTS items (
            item_id INTEGER PRIMARY KEY,
            brand INTEGER NOT NULL,
            brand_type TEXT NOT NULL,
            category TEXT NOT NULL
        );


        -- 2.6. Coupon items

        CREATE TABLE IF NOT EXISTS coupon_items (
            coupon_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,

            PRIMARY KEY (coupon_id, item_id),

            FOREIGN KEY (coupon_id)
                REFERENCES coupons(coupon_id),

            FOREIGN KEY (item_id)
                REFERENCES items(item_id)
        );


        -- 2.7. Transactions

        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id INTEGER PRIMARY KEY,
            date TEXT NOT NULL,
            customer_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            selling_price REAL NOT NULL,
            other_discount REAL NOT NULL,
            coupon_discount REAL NOT NULL,

            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id),

            FOREIGN KEY (item_id)
                REFERENCES items(item_id)
        );


        -- 2.8. Campaign offers

        CREATE TABLE IF NOT EXISTS campaign_offers (
            id INTEGER PRIMARY KEY,
            campaign_id INTEGER NOT NULL,
            coupon_id INTEGER NOT NULL,
            customer_id INTEGER NOT NULL,
            redemption_status INTEGER,
            data_source TEXT NOT NULL,

            CHECK (redemption_status IN (0, 1)),
            CHECK (data_source IN ('train', 'test')),

            CHECK (
                (data_source = 'train'
                    AND redemption_status IS NOT NULL)
                OR
                (data_source = 'test'
                    AND redemption_status IS NULL)
            ),

            FOREIGN KEY (campaign_id)
                REFERENCES campaigns(campaign_id),

            FOREIGN KEY (coupon_id)
                REFERENCES coupons(coupon_id),

            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id)
        );

    """)

    connection.commit()

    print("Database tables created successfully.")

# 3. DATA PREPARATION
def prepare_database_data(datasets):

    # 3.1. Prepare unique customer identifiers
    customers = pd.DataFrame({
        "customer_id": pd.concat([
            datasets["Customers"]["customer_id"],
            datasets["Transactions"]["customer_id"],
            datasets["Train"]["customer_id"],
            datasets["Test"]["customer_id"]
        ]).drop_duplicates().sort_values().reset_index(drop=True)
    })


    # 3.2. Prepare unique coupon identifiers
    coupons = (
        datasets["Coupons"][["coupon_id"]]
        .drop_duplicates()
        .sort_values("coupon_id")
        .reset_index(drop=True)
    )


    # 3.3. Prepare date columns
    campaigns = datasets["Campaigns"].copy()
    transactions = datasets["Transactions"].copy()

    campaigns["start_date"] = (
        campaigns["start_date"].dt.strftime("%Y-%m-%d")
    )

    campaigns["end_date"] = (
        campaigns["end_date"].dt.strftime("%Y-%m-%d")
    )

    transactions["date"] = (
        transactions["date"].dt.strftime("%Y-%m-%d")
    )


    # 3.4. Combine training and testing observations
    train = datasets["Train"].copy()
    test = datasets["Test"].copy()

    train["data_source"] = "train"
    test["data_source"] = "test"

    test["redemption_status"] = pd.NA

    campaign_offers = pd.concat(
        [train, test],
        ignore_index=True
    )

    campaign_offers["redemption_status"] = (
        campaign_offers["redemption_status"].astype("Int64")
    )


    # 3.5. Organize database tables
    database_tables = {
        "customers": customers,
        "campaigns": campaigns,
        "coupons": coupons,
        "items": datasets["Items"],
        "customer_demographics": datasets["Customers"],
        "coupon_items": datasets["Coupons"],
        "transactions": transactions,
        "campaign_offers": campaign_offers
    }

    return database_tables

# 4. DATA INSERTION
# 4.1. Convert values to SQLite-compatible types
def convert_sql_value(value):

    if pd.isna(value):

        return None

    elif isinstance(value, np.generic):

        return value.item()

    else:

        return value


# 4.2. Insert data into database tables
def insert_data(connection, database_tables):

    print("\nDATA INSERTION")

    with connection:

        # 4.2.1. Clear existing records
        for table_name in reversed(database_tables):

            connection.execute(
                f"DELETE FROM {table_name}"
            )


        # 4.2.2. Insert prepared records
        for table_name, df in database_tables.items():

            columns = ", ".join(df.columns)

            placeholders = ", ".join(
                ["?"] * len(df.columns)
            )

            query = f"""
                INSERT INTO {table_name} ({columns})
                VALUES ({placeholders})
            """

            records = (
                tuple(
                    convert_sql_value(value)
                    for value in row
                )
                for row in df.itertuples(
                    index=False,
                    name=None
                )
            )

            connection.executemany(query, records)

            print(
                f"{table_name}: {len(df):,} records inserted."
            )

# 5. DATABASE INDEXING
def create_indexes(connection):

    connection.executescript("""

        -- 5.1. Transaction indexes

        CREATE INDEX IF NOT EXISTS idx_transactions_customer_date
        ON transactions (customer_id, date);

        CREATE INDEX IF NOT EXISTS idx_transactions_item
        ON transactions (item_id);

        CREATE INDEX IF NOT EXISTS idx_transactions_date
        ON transactions (date);


        -- 5.2. Campaign offer indexes

        CREATE INDEX IF NOT EXISTS idx_offers_customer
        ON campaign_offers (customer_id);

        CREATE INDEX IF NOT EXISTS idx_offers_campaign
        ON campaign_offers (campaign_id);

        CREATE INDEX IF NOT EXISTS idx_offers_coupon
        ON campaign_offers (coupon_id);

        CREATE INDEX IF NOT EXISTS idx_offers_source
        ON campaign_offers (data_source);


        -- 5.3. Coupon item index

        CREATE INDEX IF NOT EXISTS idx_coupon_items_item
        ON coupon_items (item_id);

    """)

    connection.commit()

    print("\nDatabase indexes created successfully.")

# 6. DATABASE VERIFICATION
# 6.1. Verify database tables
def verify_tables(connection):

    query = """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name;
    """

    tables = pd.read_sql_query(query, connection)

    print("\nDATABASE TABLES")
    print(tables)

    print(f"\nTotal tables: {len(tables)}")


# 6.2. Verify inserted records
def verify_records(connection, database_tables):

    print("\nDATABASE RECORD VERIFICATION")

    total_records = 0

    for table_name, df in database_tables.items():

        query = f"SELECT COUNT(*) FROM {table_name}"

        actual_rows = connection.execute(
            query
        ).fetchone()[0]

        expected_rows = len(df)

        if actual_rows == expected_rows:

            status = "OK"

        else:

            status = "MISMATCH"

        print(
            f"{table_name}: "
            f"Expected = {expected_rows:,} | "
            f"Actual = {actual_rows:,} | "
            f"Status = {status}"
        )

        if actual_rows != expected_rows:

            raise ValueError(
                f"Incorrect record count in {table_name}"
            )

        total_records += actual_rows

    print(f"\nTotal database records: {total_records:,}")


# 6.3. Verify database integrity
def verify_integrity(connection, database_tables):

    print("\n--- DATABASE INTEGRITY VALIDATION ---")


    # 6.3.1. Verify foreign key enforcement
    foreign_keys_enabled = connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0]

    if foreign_keys_enabled != 1:

        raise ValueError("Foreign key enforcement is disabled.")

    print("Foreign key enforcement: ON")


    # 6.3.2. Verify foreign key relationships
    foreign_key_errors = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    print(
        f"Foreign key violations: {len(foreign_key_errors)}"
    )

    if foreign_key_errors:

        raise ValueError(
            "Foreign key violations detected."
        )


    # 6.3.3. Verify database structural integrity
    integrity_results = connection.execute(
        "PRAGMA integrity_check"
    ).fetchall()

    if integrity_results != [("ok",)]:

        raise ValueError(
            f"Database integrity check failed: {integrity_results}"
        )

    print("Database integrity: OK")


    # 6.3.4. Verify redemption outcomes
    query = """
        SELECT
            data_source,
            redemption_status,
            COUNT(*) AS total_records
        FROM campaign_offers
        GROUP BY
            data_source,
            redemption_status
        ORDER BY
            data_source,
            redemption_status;
    """

    redemption_summary = pd.read_sql_query(
        query,
        connection
    )

    print("\nRedemption status verification:")
    print(redemption_summary.to_string(index=False))


    # 6.3.5. Compare redemption outcomes with prepared data
    offers = database_tables["campaign_offers"]

    expected_outcomes = {}

    for source, status in [
        ("train", 0),
        ("train", 1),
        ("test", None)
    ]:

        source_mask = offers["data_source"] == source

        if status is None:

            status_mask = offers["redemption_status"].isna()

        else:

            status_mask = offers["redemption_status"] == status

        expected_outcomes[(source, status)] = int(
            (source_mask & status_mask).sum()
        )

    actual_outcomes = {
        (source, status): count
        for source, status, count
        in connection.execute(query).fetchall()
    }

    expected_outcomes = {
        key: count
        for key, count in expected_outcomes.items()
        if count > 0
    }

    if actual_outcomes != expected_outcomes:

        raise ValueError("Redemption outcome mismatch.")

    print("\nRedemption outcome comparison: OK")


    # 6.3.6. Verify redemption status storage types
    query = """
        SELECT
            typeof(redemption_status) AS storage_type,
            COUNT(*) AS total_records
        FROM campaign_offers
        GROUP BY typeof(redemption_status);
    """

    storage_summary = pd.read_sql_query(
        query,
        connection
    )

    print("\nRedemption status storage types:")
    print(storage_summary.to_string(index=False))

    valid_storage_types = {"integer", "null"}

    actual_storage_types = set(
        storage_summary["storage_type"]
    )

    if not actual_storage_types.issubset(valid_storage_types):

        raise ValueError(
            "Invalid redemption status storage type."
        )

    print("\nRedemption storage validation: OK")

# 7. ANALYTICAL SQL QUERIES
# 7.1. Q01 - Overall campaign performance
def get_overall_performance(connection):

    query = """
        SELECT
            COUNT(*) AS total_offers,
            SUM(redemption_status) AS redeemed_offers,
            COUNT(*) - SUM(redemption_status) AS not_redeemed,
            ROUND(
                100.0 * AVG(redemption_status),
                2
            ) AS redemption_rate
        FROM campaign_offers
        WHERE data_source = 'train';
    """

    return pd.read_sql_query(query, connection)


# 7.2. Q02 - Individual campaign performance
def get_campaign_performance(connection):

    query = """
        SELECT
            c.campaign_id,
            c.campaign_type,
            c.start_date,
            c.end_date,
            COUNT(*) AS total_offers,
            SUM(o.redemption_status) AS redeemed_offers,
            ROUND(
                100.0 * AVG(o.redemption_status),
                2
            ) AS redemption_rate
        FROM campaign_offers AS o
        INNER JOIN campaigns AS c
            ON o.campaign_id = c.campaign_id
        WHERE o.data_source = 'train'
        GROUP BY
            c.campaign_id,
            c.campaign_type,
            c.start_date,
            c.end_date
        ORDER BY redemption_rate DESC;
    """

    return pd.read_sql_query(query, connection)


# 7.3. Q03 - Campaign type performance
def get_campaign_type_performance(connection):

    query = """
        SELECT
            c.campaign_type,
            COUNT(DISTINCT c.campaign_id) AS total_campaigns,
            COUNT(*) AS total_offers,
            COUNT(DISTINCT o.customer_id) AS unique_customers,
            SUM(o.redemption_status) AS redeemed_offers,
            ROUND(
                100.0 * AVG(o.redemption_status),
                2
            ) AS redemption_rate
        FROM campaign_offers AS o
        INNER JOIN campaigns AS c
            ON o.campaign_id = c.campaign_id
        WHERE o.data_source = 'train'
        GROUP BY c.campaign_type
        ORDER BY redemption_rate DESC;
    """

    return pd.read_sql_query(query, connection)


# 7.4. Q04 - Customer purchasing behaviour
def get_customer_behaviour(connection):

    query = """
        SELECT
            t.customer_id,
            COUNT(*) AS transaction_records,
            COUNT(DISTINCT t.date) AS shopping_days,
            ROUND(
                SUM(t.selling_price),
                2
            ) AS total_spending,
            ROUND(
                AVG(t.selling_price),
                2
            ) AS average_record_value,
            COUNT(DISTINCT t.item_id) AS unique_products,
            COUNT(DISTINCT i.category) AS unique_categories,
            ROUND(
                SUM(ABS(t.coupon_discount)),
                2
            ) AS total_coupon_discount,
            MIN(t.date) AS first_purchase,
            MAX(t.date) AS last_purchase
        FROM transactions AS t
        INNER JOIN items AS i
            ON t.item_id = i.item_id
        GROUP BY t.customer_id
        ORDER BY total_spending DESC;
    """

    return pd.read_sql_query(query, connection)


# 7.5. Q05 - Demographic segment performance
def get_demographic_performance(connection, segment):

    valid_segments = [
        "age_range",
        "marital_status",
        "income_bracket",
        "family_size",
        "no_of_children",
        "rented"
    ]

    if segment not in valid_segments:

        raise ValueError("Invalid demographic segment.")

    query = f"""
        SELECT
            COALESCE(
                CAST(d.{segment} AS TEXT),
                'Unknown'
            ) AS segment,
            COUNT(DISTINCT o.customer_id) AS unique_customers,
            COUNT(*) AS total_offers,
            SUM(o.redemption_status) AS redeemed_offers,
            ROUND(
                100.0 * AVG(o.redemption_status),
                2
            ) AS redemption_rate
        FROM campaign_offers AS o
        LEFT JOIN customer_demographics AS d
            ON o.customer_id = d.customer_id
        WHERE o.data_source = 'train'
        GROUP BY
            COALESCE(
                CAST(d.{segment} AS TEXT),
                'Unknown'
            )
        ORDER BY redemption_rate DESC;
    """

    return pd.read_sql_query(query, connection)


# 7.6. Q06 - Individual coupon performance
def get_coupon_performance(connection):

    query = """
        SELECT
            c.coupon_id,
            COUNT(DISTINCT o.campaign_id) AS total_campaigns,
            COUNT(DISTINCT o.customer_id) AS unique_customers,
            COUNT(*) AS total_offers,
            SUM(o.redemption_status) AS redeemed_offers,
            ROUND(
                100.0 * AVG(o.redemption_status),
                2
            ) AS redemption_rate
        FROM campaign_offers AS o
        INNER JOIN coupons AS c
            ON o.coupon_id = c.coupon_id
        WHERE o.data_source = 'train'
        GROUP BY c.coupon_id
        ORDER BY
            redemption_rate DESC,
            total_offers DESC;
    """

    return pd.read_sql_query(query, connection)


# 7.7. Q07 - Customer product preferences
def get_customer_preferences(connection):

    query = """
        SELECT
            t.customer_id,
            i.category,
            COUNT(*) AS transaction_records,
            COUNT(DISTINCT t.date) AS shopping_days,
            ROUND(
                SUM(t.selling_price),
                2
            ) AS category_spending,
            ROUND(
                SUM(ABS(t.coupon_discount)),
                2
            ) AS coupon_discount
        FROM transactions AS t
        INNER JOIN items AS i
            ON t.item_id = i.item_id
        GROUP BY
            t.customer_id,
            i.category
        ORDER BY
            t.customer_id,
            category_spending DESC;
    """

    return pd.read_sql_query(query, connection)


# 7.8. Q08 - Temporal purchasing trends
def get_monthly_trends(connection):

    query = """
        SELECT
            strftime('%Y-%m', date) AS month,
            COUNT(DISTINCT customer_id) AS active_customers,
            COUNT(*) AS transaction_records,
            ROUND(
                SUM(selling_price),
                2
            ) AS total_spending,
            ROUND(
                AVG(selling_price),
                2
            ) AS average_record_value,
            ROUND(
                SUM(ABS(coupon_discount)),
                2
            ) AS total_coupon_discount,
            ROUND(
                SUM(ABS(other_discount)),
                2
            ) AS total_other_discount
        FROM transactions
        GROUP BY strftime('%Y-%m', date)
        ORDER BY month;
    """

    return pd.read_sql_query(query, connection)


# 7.9. Q09 - Customer segment and campaign interaction
def get_segment_campaign_performance(connection, segment):

    valid_segments = [
        "age_range",
        "marital_status",
        "income_bracket",
        "family_size",
        "no_of_children",
        "rented"
    ]

    if segment not in valid_segments:

        raise ValueError("Invalid demographic segment.")

    query = f"""
        SELECT
            COALESCE(
                CAST(d.{segment} AS TEXT),
                'Unknown'
            ) AS segment,
            c.campaign_type,
            COUNT(DISTINCT o.campaign_id) AS total_campaigns,
            COUNT(DISTINCT o.customer_id) AS unique_customers,
            COUNT(*) AS total_offers,
            SUM(o.redemption_status) AS redeemed_offers,
            ROUND(
                100.0 * AVG(o.redemption_status),
                2
            ) AS redemption_rate
        FROM campaign_offers AS o
        INNER JOIN campaigns AS c
            ON o.campaign_id = c.campaign_id
        LEFT JOIN customer_demographics AS d
            ON o.customer_id = d.customer_id
        WHERE o.data_source = 'train'
        GROUP BY
            COALESCE(
                CAST(d.{segment} AS TEXT),
                'Unknown'
            ),
            c.campaign_type
        ORDER BY
            segment,
            c.campaign_type;
    """

    return pd.read_sql_query(query, connection)


# 7.10. Q10 - Pre-campaign customer intelligence
def get_pre_campaign_behaviour(connection):

    query = """

        WITH customer_campaigns AS (

            SELECT DISTINCT
                o.customer_id,
                o.campaign_id,
                c.start_date
            FROM campaign_offers AS o
            INNER JOIN campaigns AS c
                ON o.campaign_id = c.campaign_id

        )

        SELECT
            cc.customer_id,
            cc.campaign_id,
            cc.start_date,

            COUNT(t.transaction_id)
                AS historical_transaction_records,

            COUNT(DISTINCT t.date)
                AS historical_shopping_days,

            ROUND(
                COALESCE(SUM(t.selling_price), 0),
                2
            ) AS historical_spending,

            ROUND(
                COALESCE(AVG(t.selling_price), 0),
                2
            ) AS historical_average_record_value,

            COUNT(DISTINCT t.item_id)
                AS historical_unique_products,

            COUNT(DISTINCT i.category)
                AS historical_unique_categories,

            ROUND(
                COALESCE(SUM(ABS(t.coupon_discount)), 0),
                2
            ) AS historical_coupon_discount,

            SUM(
                CASE
                    WHEN t.coupon_discount < 0 THEN 1
                    ELSE 0
                END
            ) AS historical_discounted_records,

            MIN(t.date)
                AS first_historical_purchase,

            MAX(t.date)
                AS last_historical_purchase,

            CAST(
                julianday(cc.start_date)
                - julianday(MAX(t.date))
                AS INTEGER
            ) AS recency_days,

            CASE
                WHEN COUNT(t.transaction_id) > 0 THEN 1
                ELSE 0
            END AS has_purchase_history

        FROM customer_campaigns AS cc

        LEFT JOIN transactions AS t
            ON cc.customer_id = t.customer_id
            AND t.date < cc.start_date

        LEFT JOIN items AS i
            ON t.item_id = i.item_id

        GROUP BY
            cc.customer_id,
            cc.campaign_id,
            cc.start_date

        ORDER BY
            cc.start_date,
            cc.customer_id;
    """

    return pd.read_sql_query(query, connection)


# 7.11. Execute analytical queries
def run_analytical_queries(connection):

    print("\n--- ANALYTICAL SQL QUERIES ---")

    analytical_queries = {
        "Q01 - Overall Campaign Performance":
            get_overall_performance,

        "Q02 - Individual Campaign Performance":
            get_campaign_performance,

        "Q03 - Campaign Type Performance":
            get_campaign_type_performance,

        "Q04 - Customer Purchasing Behaviour":
            get_customer_behaviour,

        "Q06 - Individual Coupon Performance":
            get_coupon_performance,

        "Q07 - Customer Product Preferences":
            get_customer_preferences,

        "Q08 - Temporal Purchasing Trends":
            get_monthly_trends
    }

    demographic_segments = [
        "age_range",
        "marital_status",
        "income_bracket",
        "family_size",
        "no_of_children",
        "rented"
    ]


    # 7.11.1. Execute Q01 to Q04
    for query_name, query_function in list(
        analytical_queries.items()
    )[:4]:

        print(f"\n--- {query_name} ---")

        results = query_function(connection)

        print(results.head(20).to_string(index=False))

        print(f"\nTotal result rows: {len(results):,}")


    # 7.11.2. Execute Q05
    print("\n--- Q05 - Demographic Segment Performance ---")

    for segment in demographic_segments:

        print(f"\nSegment: {segment}")

        results = get_demographic_performance(
            connection,
            segment
        )

        print(results.to_string(index=False))

        print(f"Total result rows: {len(results):,}")


    # 7.11.3. Execute Q06 to Q08
    for query_name, query_function in list(
        analytical_queries.items()
    )[4:]:

        print(f"\n--- {query_name} ---")

        results = query_function(connection)

        print(results.head(20).to_string(index=False))

        print(f"\nTotal result rows: {len(results):,}")


    # 7.11.4. Execute Q09
    print(
        "\n--- Q09 - Customer Segment and Campaign Interaction ---"
    )

    for segment in demographic_segments:

        print(f"\nSegment: {segment}")

        results = get_segment_campaign_performance(
            connection,
            segment
        )

        print(results.to_string(index=False))

        print(f"Total result rows: {len(results):,}")


    # 7.11.5. Execute Q10
    print(
        "\n--- Q10 - Pre-Campaign Customer Intelligence ---"
    )

    results = get_pre_campaign_behaviour(connection)

    print(results.head(20).to_string(index=False))

    print(f"\nTotal result rows: {len(results):,}")


    # 7.11.6. Validate pre-campaign customer features
    expected_pairs = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT
                customer_id,
                campaign_id
            FROM campaign_offers
        );
    """).fetchone()[0]

    duplicate_pairs = results.duplicated(
        subset=["customer_id", "campaign_id"]
    ).sum()

    customers_without_history = (
        results["has_purchase_history"] == 0
    ).sum()

    campaign_dates = pd.to_datetime(
        results["start_date"]
    )

    last_purchase_dates = pd.to_datetime(
        results["last_historical_purchase"]
    )

    temporal_violations = (
        last_purchase_dates >= campaign_dates
    ).sum()

    print("\nPre-campaign feature validation:")

    print(f"Expected customer-campaign pairs: {expected_pairs:,}")

    print(f"Actual customer-campaign pairs: {len(results):,}")

    print(f"Duplicate customer-campaign pairs: {duplicate_pairs:,}")

    print(
        f"Customer-campaign pairs without prior history: "
        f"{customers_without_history:,}"
    )

    print(f"Temporal violations: {temporal_violations:,}")

    if len(results) != expected_pairs:

        raise ValueError(
            "Incorrect number of customer-campaign pairs."
        )

    if duplicate_pairs > 0:

        raise ValueError(
            "Duplicate customer-campaign pairs detected."
        )

    if temporal_violations > 0:

        raise ValueError(
            "Future transaction information detected."
        )

    print("Pre-campaign feature validation: OK")

# 8. MAIN EXECUTION
def main():

    print("\nDATABASE CREATION STARTED")


    # 8.1. Load and clean the original datasets

    datasets = load_data()

    datasets = clean_data(datasets)


    # 8.2. Prepare the relational tables

    database_tables = prepare_database_data(datasets)


    # 8.3. Connect to SQLite

    connection = connect_database()

    try:

        # 8.4. Create database tables

        create_tables(connection)


        # 8.5. Insert records

        insert_data(connection, database_tables)


        # 8.6. Create database indexes

        create_indexes(connection)


        # 8.7. Verify database tables

        verify_tables(connection)


        # 8.8. Verify inserted records

        verify_records(connection, database_tables)


        # 8.9. Verify database integrity

        verify_integrity(connection, database_tables)


        # 8.10. Execute analytical SQL queries

        run_analytical_queries(connection)

    finally:

        connection.close()

    print("\nDATABASE CREATION COMPLETED")


if __name__ == "__main__":
    main()
