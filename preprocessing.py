import pandas as pd
import numpy as np

# 1. DATA LOADING AND ORGANIZATION
def load_data():

    # 1.1. Load the datasets
    campaigns = pd.read_csv("data/campaign_data.csv")
    coupons = pd.read_csv("data/coupon_item_mapping.csv")
    customers = pd.read_csv("data/customer_demographics.csv")
    transactions = pd.read_csv("data/customer_transaction_data.csv")
    items = pd.read_csv("data/item_data.csv")
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test_QyjYwdj.csv")
    sample_submission = pd.read_csv("data/sample_submission_Byiv0dS.csv")

    # 1.2. Organize the datasets
    datasets = {
        "Campaigns": campaigns,
        "Coupons": coupons,
        "Customers": customers,
        "Transactions": transactions,
        "Items": items,
        "Train": train,
        "Test": test,
        "Sample Submission": sample_submission
    }

    return datasets

# 2. DATA INSPECTION
def inspect_data(datasets):

    for name, df in datasets.items():

        print(f"\n--- {name.upper()} ---")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        print("\nFirst five rows:")
        print(df.head())

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        print(df.isna().sum())

        print("\nDuplicate rows:")
        print(df.duplicated().sum())

# 3. DATA PROFILING
def profile_data(datasets):

    transactions = datasets["Transactions"]

    # 3.1. Inspect categorical variables
    categorical_columns = {
        "Campaigns": ["campaign_type"],
        "Customers": [
            "age_range",
            "marital_status",
            "rented",
            "family_size",
            "no_of_children",
            "income_bracket"
        ],
        "Items": ["brand_type", "category"],
        "Train": ["redemption_status"]
    }

    for name, columns in categorical_columns.items():

        print(f"\n--- {name.upper()} ---")

        for column in columns:
            print(f"\n{column}:")
            print(datasets[name][column].value_counts(dropna=False))

    # 3.2. Inspect numerical variables
    numerical_columns = [
        "quantity",
        "selling_price",
        "other_discount",
        "coupon_discount"
    ]

    print("\n--- TRANSACTION STATISTICS ---")
    print(transactions[numerical_columns].describe().round(2))

# 4. DATA VALIDATION
def validate_data(datasets):

    campaigns = datasets["Campaigns"]
    coupons = datasets["Coupons"]
    customers = datasets["Customers"]
    transactions = datasets["Transactions"]
    items = datasets["Items"]
    train = datasets["Train"]
    test = datasets["Test"]

    # 4.1. Validate unique identifiers
    print("\n--- UNIQUE IDENTIFIERS ---")

    unique_identifiers = {
        "Campaigns": "campaign_id",
        "Customers": "customer_id",
        "Items": "item_id",
        "Train": "id",
        "Test": "id"
    }

    for name, column in unique_identifiers.items():

        df = datasets[name]

        print(f"\n{name}")
        print(f"Total rows: {len(df)}")
        print(f"Unique IDs: {df[column].nunique()}")
        print(f"Duplicate IDs: {df[column].duplicated().sum()}")

    # 4.2. Count unique entities
    print("\n--- UNIQUE ENTITIES ---")

    print("Coupons:", coupons["coupon_id"].nunique())
    print("Products in coupon mapping:", coupons["item_id"].nunique())
    print("Customers with demographics:", customers["customer_id"].nunique())
    print("Customers in transactions:", transactions["customer_id"].nunique())
    print("Customers in train:", train["customer_id"].nunique())
    print("Customers in test:", test["customer_id"].nunique())
    print("Campaigns in train:", train["campaign_id"].nunique())
    print("Campaigns in test:", test["campaign_id"].nunique())

    # 4.3. Validate relationships between tables
    print("\n--- RELATIONSHIP VALIDATION ---")

    print("Train: unknown campaigns")
    print((~train["campaign_id"].isin(campaigns["campaign_id"])).sum())

    print("\nTrain: unknown coupons")
    print((~train["coupon_id"].isin(coupons["coupon_id"])).sum())

    print("\nTest: unknown campaigns")
    print((~test["campaign_id"].isin(campaigns["campaign_id"])).sum())

    print("\nTest: unknown coupons")
    print((~test["coupon_id"].isin(coupons["coupon_id"])).sum())

    print("\nTransactions: unknown products")
    print((~transactions["item_id"].isin(items["item_id"])).sum())

    print("\nCoupon mapping: unknown products")
    print((~coupons["item_id"].isin(items["item_id"])).sum())

    print("\nTransactions: rows without customer demographics")
    print(
        (~transactions["customer_id"].isin(
            customers["customer_id"]
        )).sum()
    )

    # 4.4. Investigate extreme quantities
    print("\n--- HIGHEST PURCHASE QUANTITIES ---")

    largest_quantities = transactions.nlargest(10, "quantity")

    print(
        largest_quantities.merge(
            items[["item_id", "category"]],
            on="item_id",
            how="left"
        )
    )

    # 4.5. Validate customer coverage
    print("\n--- CUSTOMER COVERAGE ---")

    print("Train customers without transaction history:")
    print(
        train.loc[
            ~train["customer_id"].isin(transactions["customer_id"]),
            "customer_id"
        ].nunique()
    )

    print("\nTest customers without transaction history:")
    print(
        test.loc[
            ~test["customer_id"].isin(transactions["customer_id"]),
            "customer_id"
        ].nunique()
    )

    print("\nTransaction customers without demographics:")
    print(
        transactions.loc[
            ~transactions["customer_id"].isin(customers["customer_id"]),
            "customer_id"
        ].nunique()
    )

    # 4.6. Investigate missing demographic values
    print("\n--- FAMILY SIZE AND NUMBER OF CHILDREN ---")

    print(
        pd.crosstab(
            customers["family_size"],
            customers["no_of_children"].fillna("Unknown")
        )
    )

    # 4.7. Validate train and test separation
    print("\n--- TRAIN AND TEST SEPARATION ---")

    print("Shared campaign IDs:")
    print(
        train.loc[
            train["campaign_id"].isin(test["campaign_id"]),
            "campaign_id"
        ].unique()
    )

    print("\nShared record IDs:")
    print(
        train.loc[
            train["id"].isin(test["id"]),
            "id"
        ].nunique()
    )

# 5. DATA CLEANING
def clean_data(datasets):

    campaigns = datasets["Campaigns"]
    customers = datasets["Customers"]
    transactions = datasets["Transactions"]
    items = datasets["Items"]

    # 5.1. Convert date columns
    campaigns["start_date"] = pd.to_datetime(
        campaigns["start_date"],
        format="%d/%m/%y"
    )

    campaigns["end_date"] = pd.to_datetime(
        campaigns["end_date"],
        format="%d/%m/%y"
    )

    transactions["date"] = pd.to_datetime(
        transactions["date"],
        format="%Y-%m-%d"
    )

    # 5.2. Correct category spelling
    items["category"] = items["category"].replace(
        "Restauarant",
        "Restaurant"
    )

    # 5.3. Handle missing demographic values
    customers["marital_status"] = (
        customers["marital_status"].fillna("Unknown")
    )

    customers["no_of_children"] = (
        customers["no_of_children"].fillna("Unknown")
    )

    # 5.4. Handle duplicate rows

    # Identical transaction rows are retained because
    # no unique transaction identifier is available.

    # 5.5. Handle extreme values

    # Extreme quantities are retained because their units
    # of measurement are not documented.

    # Negative discounts are retained because they appear
    # to represent reductions in the purchase price.

    return datasets

# 6. FINAL DATA QUALITY VERIFICATION
def verify_data(datasets):

    campaigns = datasets["Campaigns"]
    customers = datasets["Customers"]
    transactions = datasets["Transactions"]
    items = datasets["Items"]

    # 6.1. Verify date conversion
    print("\n--- DATE CONVERSION ---")

    print(campaigns.dtypes)
    print(transactions.dtypes)

    print("\nCampaign period:")
    print("Start:", campaigns["start_date"].min())
    print("End:", campaigns["end_date"].max())

    print("\nTransaction period:")
    print("Start:", transactions["date"].min())
    print("End:", transactions["date"].max())

    print("\nInvalid campaign periods:")
    print(
        (campaigns["end_date"] < campaigns["start_date"]).sum()
    )

    # 6.2. Verify category correction
    print("\n--- CORRECTED PRODUCT CATEGORIES ---")
    print(items["category"].value_counts())

    # 6.3. Verify missing value treatment
    print("\n--- MISSING VALUES AFTER CLEANING ---")
    print(customers.isna().sum())

    print("\nMarital status:")
    print(customers["marital_status"].value_counts())

    print("\nNumber of children:")
    print(customers["no_of_children"].value_counts())

    # 6.4. Verify all datasets after cleaning
    print("\n--- FINAL DATA QUALITY SUMMARY ---")

    for name, df in datasets.items():

        print(f"\n{name}")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")
        print(f"Missing values: {df.isna().sum().sum()}")
        print(f"Duplicate rows: {df.duplicated().sum()}")


# 7. MAIN EXECUTION
def main():

    print("\n DATA PREPROCESSING STARTED")

    datasets = load_data()

    inspect_data(datasets)

    profile_data(datasets)

    validate_data(datasets)

    datasets = clean_data(datasets)

    verify_data(datasets)

    print("\n DATA PREPROCESSING COMPLETED")

    return datasets


if __name__ == "__main__":
    main()
