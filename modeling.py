# 01. LIBRARY IMPORTS
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import average_precision_score

from database import (
    connect_database,
    get_pre_campaign_behaviour
)

# 02. MODELLING CONFIGURATION
RANDOM_STATE = 42

TARGET_COLUMN = "redemption_status"

PRIOR_STRENGTH = 100

MINIMUM_HISTORICAL_OFFERS = 100

MINIMUM_HISTORICAL_REDEMPTIONS = 5

DEFAULT_REDEMPTION_PRIOR = 0.01

DEFAULT_SELECTION_RATE = 0.10


# 2.1. Numerical features
NUMERICAL_FEATURES = [

    # Customer purchasing behaviour

    "historical_shopping_days",
    "historical_spending",
    "historical_average_record_value",
    "historical_unique_categories",
    "historical_coupon_discount",
    "recency_days",
    "coupon_engagement",
    "history_duration_days",
    "daily_historical_spending",
    "has_purchase_history",
    "transaction_data_gap_days",

    # Campaign characteristics

    "campaign_duration",
    "campaign_start_month",

    # Coupon characteristics

    "coupon_product_count",
    "coupon_category_count",
    "coupon_brand_count",
    "established_brand_share",

    # Customer-coupon affinity

    "matching_categories",
    "category_match_ratio",
    "matching_category_spending",
    "category_spending_share",

    # Historical campaign performance

    "campaign_type_prior_offers",
    "campaign_type_prior_rate",

    # Historical coupon performance

    "coupon_prior_offers",
    "coupon_prior_rate",

    # Historical customer response

    "customer_prior_offers",
    "customer_prior_rate"

]


# 2.2. Categorical features
CATEGORICAL_FEATURES = [
    "campaign_type",
    "dominant_coupon_category"
]


# 2.3. Optional demographic features
DEMOGRAPHIC_FEATURES = [
    "age_range",
    "marital_status",
    "rented",
    "family_size",
    "no_of_children",
    "income_bracket"
]


# Demographic information is excluded from the initial
# predictive model because its collection date is unknown.

USE_DEMOGRAPHICS = False

if USE_DEMOGRAPHICS:

    CATEGORICAL_FEATURES = (
        CATEGORICAL_FEATURES
        + DEMOGRAPHIC_FEATURES
    )


FEATURE_COLUMNS = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

# 03. DATA LOADING AND TARGET VALIDATION
# 3.1. Load individual marketing offers
def load_modelling_data(connection):

    print("\nMODELLING DATA LOADING")

    query = """
        SELECT
            o.id,
            o.customer_id,
            o.campaign_id,
            o.coupon_id,
            o.redemption_status,
            o.data_source,
            c.campaign_type,
            c.start_date,
            c.end_date,
            d.age_range,
            d.marital_status,
            d.rented,
            d.family_size,
            d.no_of_children,
            d.income_bracket

        FROM campaign_offers AS o

        INNER JOIN campaigns AS c
            ON o.campaign_id = c.campaign_id

        LEFT JOIN customer_demographics AS d
            ON o.customer_id = d.customer_id

        ORDER BY
            c.start_date,
            o.id;
    """

    offers = pd.read_sql_query(
        query,
        connection
    )

    offers["start_date"] = pd.to_datetime(
        offers["start_date"]
    )

    offers["end_date"] = pd.to_datetime(
        offers["end_date"]
    )


    # Load previously constructed customer history

    customer_history = get_pre_campaign_behaviour(
        connection
    )


    # Load coupon-product relationships

    query = """
        SELECT
            ci.coupon_id,
            i.item_id,
            i.brand,
            i.brand_type,
            i.category

        FROM coupon_items AS ci

        INNER JOIN items AS i
            ON ci.item_id = i.item_id;
    """

    coupon_products = pd.read_sql_query(
        query,
        connection
    )


    # Load transaction observation boundaries

    query = """
        SELECT
            MIN(date) AS first_date,
            MAX(date) AS last_date
        FROM transactions;
    """

    observation_period = pd.read_sql_query(
        query,
        connection
    )

    datasets = {
        "Offers": offers,
        "Customer History": customer_history,
        "Coupon Products": coupon_products,
        "Observation Period": observation_period
    }

    for name, dataframe in datasets.items():

        print(
            f"{name}: "
            f"{len(dataframe):,} records loaded."
        )

    return datasets


# 3.2. Validate known and unknown outcomes
def inspect_target(offers):

    print("\n--- TARGET VARIABLE VALIDATION ---")

    labelled = offers[
        offers["data_source"] == "train"
    ].copy()

    unlabelled = offers[
        offers["data_source"] == "test"
    ].copy()

    if labelled[TARGET_COLUMN].isna().any():

        raise ValueError(
            "Missing target values in labelled data."
        )

    if not labelled[TARGET_COLUMN].isin([0, 1]).all():

        raise ValueError(
            "Invalid target values."
        )

    if unlabelled[TARGET_COLUMN].notna().any():

        raise ValueError(
            "Unexpected target values in unlabelled data."
        )

    if offers["id"].duplicated().any():

        raise ValueError(
            "Duplicate offer identifiers detected."
        )

    if len(labelled) + len(unlabelled) != len(offers):

        raise ValueError(
            "Unexpected data source detected."
        )

    redeemed = int(
        labelled[TARGET_COLUMN].sum()
    )

    not_redeemed = len(labelled) - redeemed

    print(f"Labelled offers: {len(labelled):,}")
    print(f"Unlabelled offers: {len(unlabelled):,}")
    print(f"Redeemed offers: {redeemed:,}")
    print(f"Not redeemed offers: {not_redeemed:,}")

    print(
        f"Redemption rate: "
        f"{labelled[TARGET_COLUMN].mean() * 100:.4f}%"
    )

    print("Target variable validation: OK")

    return labelled, unlabelled


# 04. CUSTOMER FEATURE ENGINEERING
def create_customer_features(
    customer_history,
    observation_period
):

    print("\nCUSTOMER FEATURE ENGINEERING")

    features = customer_history.copy()

    date_columns = [
        "start_date",
        "first_historical_purchase",
        "last_historical_purchase"
    ]

    for column in date_columns:

        features[column] = pd.to_datetime(
            features[column]
        )


    # 4.1. Historical coupon engagement
    features["coupon_engagement"] = (

        features["historical_discounted_records"]

        / features["historical_transaction_records"]
        .replace(0, np.nan)

    ).fillna(0)


    # 4.2. Transaction data availability
    last_observed_date = pd.Timestamp(
        observation_period["last_date"].iloc[0]
    )

    features["transaction_data_gap_days"] = (

        features["start_date"] - last_observed_date

    ).dt.days.clip(lower=0)


    # 4.3. Historical observation duration
    available_end_date = features[
        "start_date"
    ].clip(
        upper=last_observed_date + pd.Timedelta(days=1)
    )

    features["history_duration_days"] = (

        available_end_date
        - features["first_historical_purchase"]

    ).dt.days


    # 4.4. Normalized historical spending
    features["daily_historical_spending"] = (

        features["historical_spending"]

        / features["history_duration_days"]
        .replace(0, np.nan)

    )


    # 4.5. Validate temporal consistency
    temporal_violations = (

        features["last_historical_purchase"]
        >= features["start_date"]

    ).sum()

    duplicate_pairs = features.duplicated(
        subset=[
            "customer_id",
            "campaign_id"
        ]
    ).sum()

    if temporal_violations > 0:

        raise ValueError(
            "Temporal violations in customer features."
        )

    if duplicate_pairs > 0:

        raise ValueError(
            "Duplicate customer-campaign profiles."
        )

    print(
        f"Customer-campaign profiles: "
        f"{len(features):,}"
    )

    print(
        f"Temporal violations: "
        f"{temporal_violations:,}"
    )

    print(
        f"Duplicate profiles: "
        f"{duplicate_pairs:,}"
    )

    print("Customer features created successfully.")

    return features


# 05. CAMPAIGN FEATURE ENGINEERING
def create_campaign_features(offers):

    print("\nCAMPAIGN FEATURE ENGINEERING")

    features = offers.copy()


    # 5.1. Planned campaign duration
    features["campaign_duration"] = (

        features["end_date"]
        - features["start_date"]

    ).dt.days + 1


    # 5.2. Campaign starting month
    features["campaign_start_month"] = (
        features["start_date"].dt.month
    )


    # 5.3. Validate campaign duration
    invalid_duration = (

        features["campaign_duration"] <= 0

    ).sum()

    if invalid_duration > 0:

        raise ValueError(
            "Invalid campaign duration detected."
        )

    print(
        f"Unique campaigns: "
        f"{features['campaign_id'].nunique():,}"
    )

    print("Campaign features created successfully.")

    return features

# 06. COUPON FEATURE ENGINEERING
def create_coupon_features(coupon_products):

    print("\nCOUPON FEATURE ENGINEERING")

    products = coupon_products.copy()


    # 6.1. Identify established brands
    products["is_established_brand"] = (

        products["brand_type"] == "Established"

    ).astype(int)


    # 6.2. Aggregate coupon characteristics
    coupon_features = (

        products.groupby("coupon_id")

        .agg(

            coupon_product_count=(
                "item_id",
                "nunique"
            ),

            coupon_category_count=(
                "category",
                "nunique"
            ),

            coupon_brand_count=(
                "brand",
                "nunique"
            ),

            established_brand_share=(
                "is_established_brand",
                "mean"
            )

        )

        .reset_index()

    )


    # 6.3. Identify the dominant coupon category
    category_counts = (

        products.groupby(
            ["coupon_id", "category"]
        )

        ["item_id"]

        .nunique()

        .reset_index(
            name="product_count"
        )

    )

    dominant_categories = (

        category_counts.sort_values(

            [
                "coupon_id",
                "product_count",
                "category"
            ],

            ascending=[
                True,
                False,
                True
            ]

        )

        .drop_duplicates(
            subset="coupon_id"
        )

        [["coupon_id", "category"]]

        .rename(
            columns={
                "category":
                    "dominant_coupon_category"
            }
        )

    )

    coupon_features = coupon_features.merge(

        dominant_categories,

        on="coupon_id",

        how="left",

        validate="one_to_one"

    )

    print(
        f"Coupon profiles: "
        f"{len(coupon_features):,}"
    )

    print("Coupon features created successfully.")

    return coupon_features

# 07. CUSTOMER-COUPON AFFINITY
# 7.1. Retrieve historical customer category preferences
def load_historical_category_preferences(connection):

    print("\nHISTORICAL CATEGORY PREFERENCES")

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
            i.category,

            COUNT(t.transaction_id)
                AS category_transaction_records,

            COUNT(DISTINCT t.item_id)
                AS category_unique_products,

            SUM(t.selling_price)
                AS category_spending

        FROM customer_campaigns AS cc

        INNER JOIN transactions AS t
            ON cc.customer_id = t.customer_id
            AND t.date < cc.start_date

        INNER JOIN items AS i
            ON t.item_id = i.item_id

        GROUP BY
            cc.customer_id,
            cc.campaign_id,
            i.category;
    """

    preferences = pd.read_sql_query(
        query,
        connection
    )

    print(
        f"Historical customer-campaign-category records: "
        f"{len(preferences):,}"
    )

    return preferences


# 7.2. Construct customer-coupon category affinity
def create_affinity_features(
    offers,
    coupon_products,
    coupon_features,
    customer_history,
    preferences
):

    print("\nCUSTOMER-COUPON AFFINITY")


    # Identify unique categories covered by each coupon

    coupon_categories = (

        coupon_products[
            ["coupon_id", "category"]
        ]

        .drop_duplicates()

    )


    # Associate each offer with its eligible categories

    offer_categories = offers[

        [
            "id",
            "customer_id",
            "campaign_id",
            "coupon_id"
        ]

    ].merge(

        coupon_categories,

        on="coupon_id",

        how="left"

    )


    # Match coupon categories with historical preferences

    matched_categories = offer_categories.merge(

        preferences,

        on=[
            "customer_id",
            "campaign_id",
            "category"
        ],

        how="left",

        validate="many_to_one"

    )


    # Determine whether the customer previously
    # purchased products in each eligible category

    matched_categories["category_match"] = (

        matched_categories[
            "category_transaction_records"
        ]

        .fillna(0)

        .gt(0)

        .astype(int)

    )

    matched_categories["category_spending"] = (

        matched_categories["category_spending"]

        .fillna(0)

    )


    # Aggregate affinity indicators at offer level

    affinity = (

        matched_categories.groupby("id")

        .agg(

            matching_categories=(
                "category_match",
                "sum"
            ),

            matching_category_spending=(
                "category_spending",
                "sum"
            )

        )

        .reset_index()

    )


    # Add coupon category counts

    affinity = affinity.merge(

        offers[
            [
                "id",
                "customer_id",
                "campaign_id",
                "coupon_id"
            ]
        ],

        on="id",

        how="left",

        validate="one_to_one"

    )

    affinity = affinity.merge(

        coupon_features[
            [
                "coupon_id",
                "coupon_category_count"
            ]
        ],

        on="coupon_id",

        how="left",

        validate="many_to_one"

    )


    # Add historical customer spending

    affinity = affinity.merge(

        customer_history[
            [
                "customer_id",
                "campaign_id",
                "historical_spending"
            ]
        ],

        on=[
            "customer_id",
            "campaign_id"
        ],

        how="left",

        validate="many_to_one"

    )


    # Calculate the proportion of matching categories

    affinity["category_match_ratio"] = (

        affinity["matching_categories"]

        / affinity["coupon_category_count"]
        .replace(0, np.nan)

    ).fillna(0)


    # Calculate the proportion of historical spending
    # associated with coupon categories

    affinity["category_spending_share"] = (

        affinity["matching_category_spending"]

        / affinity["historical_spending"]
        .replace(0, np.nan)

    ).fillna(0)


    # Validate affinity ratios

    ratio_columns = [
        "category_match_ratio",
        "category_spending_share"
    ]

    for column in ratio_columns:

        invalid_values = (

            (affinity[column] < -0.000001)

            | (affinity[column] > 1.00001)

        ).sum()

        if invalid_values > 0:

            raise ValueError(
                f"Invalid affinity ratio: {column}"
            )

        affinity[column] = affinity[column].clip(
            lower=0,
            upper=1
        )


    # Keep only offer-level affinity indicators

    affinity = affinity[

        [
            "id",
            "matching_categories",
            "matching_category_spending",
            "category_match_ratio",
            "category_spending_share"
        ]

    ]

    print(
        f"Offer-level affinity profiles: "
        f"{len(affinity):,}"
    )

    print(
        f"Average category match ratio: "
        f"{affinity['category_match_ratio'].mean():.4f}"
    )

    print(
        f"Average category spending share: "
        f"{affinity['category_spending_share'].mean():.4f}"
    )

    print("Affinity features created successfully.")

    return affinity

# 08. HISTORICAL PERFORMANCE AND EVIDENCE
# 8.1. Calculate smoothed historical redemption rates
def calculate_historical_statistics(
    historical_data,
    group_column,
    prefix,
    global_prior
):

    statistics = (

        historical_data.groupby(group_column)

        [TARGET_COLUMN]

        .agg(["count", "sum"])

        .reset_index()

    )

    statistics = statistics.rename(

        columns={

            "count":
                f"{prefix}_prior_offers",

            "sum":
                f"{prefix}_prior_redemptions"

        }

    )


    # Bayesian-style smoothing reduces the influence
    # of extremely small historical samples

    statistics[f"{prefix}_prior_rate"] = (

        statistics[f"{prefix}_prior_redemptions"]

        + PRIOR_STRENGTH * global_prior

    ) / (

        statistics[f"{prefix}_prior_offers"]

        + PRIOR_STRENGTH

    )

    return statistics


# 8.2. Construct historical outcome-based features
def create_historical_performance_features(offers):

    print("\nHISTORICAL PERFORMANCE FEATURES")

    labelled = offers[

        offers["data_source"] == "train"

    ].copy()

    campaign_dates = sorted(

        offers["start_date"].unique()

    )

    historical_results = []

    grouping_definitions = {

        "campaign_type": "campaign_type",

        "coupon_id": "coupon",

        "customer_id": "customer"

    }

    for campaign_date in campaign_dates:


        # Select offers belonging to the current date

        current_offers = offers[

            offers["start_date"] == campaign_date

        ].copy()


        # Only completed campaigns can provide
        # historical redemption outcomes

        historical_data = labelled[

            labelled["end_date"] < campaign_date

        ].copy()


        # Determine the historical global redemption rate

        if historical_data.empty:

            global_prior = DEFAULT_REDEMPTION_PRIOR

        else:

            global_prior = historical_data[
                TARGET_COLUMN
            ].mean()


        current_offers["historical_global_rate"] = (
            global_prior
        )


        # Create historical indicators for each group

        for group_column, prefix in (

            grouping_definitions.items()

        ):

            statistics = calculate_historical_statistics(

                historical_data,

                group_column,

                prefix,

                global_prior

            )

            current_offers = current_offers.merge(

                statistics,

                on=group_column,

                how="left",

                validate="many_to_one"

            )

            count_columns = [

                f"{prefix}_prior_offers",

                f"{prefix}_prior_redemptions"

            ]

            for column in count_columns:

                current_offers[column] = (

                    current_offers[column]

                    .fillna(0)

                    .astype(int)

                )

            rate_column = f"{prefix}_prior_rate"

            current_offers[rate_column] = (

                current_offers[rate_column]

                .fillna(global_prior)

            )


        # Verify historical outcome availability

        if not historical_data.empty:

            latest_historical_end = (

                historical_data["end_date"].max()

            )

            if latest_historical_end >= campaign_date:

                raise ValueError(
                    "Historical outcome leakage detected."
                )


        historical_columns = [

            "id",

            "historical_global_rate",

            "campaign_type_prior_offers",
            "campaign_type_prior_redemptions",
            "campaign_type_prior_rate",

            "coupon_prior_offers",
            "coupon_prior_redemptions",
            "coupon_prior_rate",

            "customer_prior_offers",
            "customer_prior_redemptions",
            "customer_prior_rate"

        ]

        historical_results.append(

            current_offers[historical_columns]

        )

        print(

            f"Prediction date: "
            f"{pd.Timestamp(campaign_date).date()} | "

            f"Available historical offers: "
            f"{len(historical_data):,}"

        )

    historical_features = pd.concat(

        historical_results,

        ignore_index=True

    )

    if historical_features["id"].duplicated().any():

        raise ValueError(
            "Duplicate historical offer features."
        )

    print(
        f"Historical performance profiles: "
        f"{len(historical_features):,}"
    )

    print("Historical outcome validation: OK")

    return historical_features

# 09. FEATURE INTEGRATION
def integrate_features(
    offers,
    customer_features,
    coupon_features,
    affinity_features,
    historical_features
):

    print("\nFEATURE INTEGRATION")

    modelling_data = offers.copy()

    initial_records = len(modelling_data)


    # 9.1. Integrate customer behaviour
    customer_columns = [

        "customer_id",
        "campaign_id",

        "historical_shopping_days",
        "historical_spending",
        "historical_average_record_value",
        "historical_unique_categories",
        "historical_coupon_discount",
        "recency_days",
        "coupon_engagement",
        "history_duration_days",
        "daily_historical_spending",
        "has_purchase_history",
        "transaction_data_gap_days"

    ]

    modelling_data = modelling_data.merge(

        customer_features[customer_columns],

        on=[
            "customer_id",
            "campaign_id"
        ],

        how="left",

        validate="many_to_one"

    )


    # 9.2. Integrate coupon characteristics
    modelling_data = modelling_data.merge(

        coupon_features,

        on="coupon_id",

        how="left",

        validate="many_to_one"

    )


    # 9.3. Integrate customer-coupon affinity
    modelling_data = modelling_data.merge(

        affinity_features,

        on="id",

        how="left",

        validate="one_to_one"

    )


    # 9.4. Integrate historical performance
    modelling_data = modelling_data.merge(

        historical_features,

        on="id",

        how="left",

        validate="one_to_one"

    )


    # 9.5. Verify record preservation
    if len(modelling_data) != initial_records:

        raise ValueError(
            "Offer count changed during feature integration."
        )

    if modelling_data["id"].duplicated().any():

        raise ValueError(
            "Duplicate offers after feature integration."
        )


    # 9.6. Verify required features
    missing_columns = [

        column

        for column in FEATURE_COLUMNS

        if column not in modelling_data.columns

    ]

    if missing_columns:

        raise ValueError(

            f"Missing required features: "
            f"{missing_columns}"

        )


    # 9.7. Standardize categorical values
    for column in CATEGORICAL_FEATURES:

        modelling_data[column] = (

            modelling_data[column]

            .astype("string")

            .fillna("Unavailable")

            .astype(str)

        )


    # 9.8. Replace invalid numerical values
    modelling_data[NUMERICAL_FEATURES] = (

        modelling_data[NUMERICAL_FEATURES]

        .replace(
            [np.inf, -np.inf],
            np.nan
        )

    )


    # 9.9. Report final feature availability
    missing_values = (

        modelling_data[FEATURE_COLUMNS]

        .isna()

        .sum()

    )

    print(
        f"Initial offer records: "
        f"{initial_records:,}"
    )

    print(
        f"Final offer records: "
        f"{len(modelling_data):,}"
    )

    print(
        f"Numerical features: "
        f"{len(NUMERICAL_FEATURES)}"
    )

    print(
        f"Categorical features: "
        f"{len(CATEGORICAL_FEATURES)}"
    )

    print(
        f"Total predictive features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    print("\nMissing values by feature:")

    print(
        missing_values.to_string()
    )

    print("Feature integration validation: OK")

    return modelling_data


# 10. TEMPORAL DATA SPLITTING
# 10.1. Display dataset partition information
def describe_partition(name, dataframe):

    print(f"\n{name}")

    print(f"Offers: {len(dataframe):,}")

    print(
        f"Campaigns: "
        f"{dataframe['campaign_id'].nunique():,}"
    )

    print(
        f"Start date: "
        f"{dataframe['start_date'].min().date()}"
    )

    print(
        f"Latest campaign end: "
        f"{dataframe['end_date'].max().date()}"
    )

    print(
        f"Redeemed offers: "
        f"{int(dataframe[TARGET_COLUMN].sum()):,}"
    )

    print(
        f"Redemption rate: "
        f"{dataframe[TARGET_COLUMN].mean() * 100:.4f}%"
    )


# 10.2. Construct chronological partitions
def create_temporal_split(modelling_data):

    print("\nTEMPORAL DATA SPLITTING")

    labelled = modelling_data[

        modelling_data["data_source"] == "train"

    ].copy()

    unlabelled = modelling_data[

        modelling_data["data_source"] == "test"

    ].copy()

    labelled[TARGET_COLUMN] = (

        labelled[TARGET_COLUMN].astype(int)

    )

    campaign_dates = sorted(

        labelled["start_date"].unique()

    )

    if len(campaign_dates) < 3:

        raise ValueError(
            "Insufficient campaign dates for temporal splitting."
        )


    # Search for chronological boundaries while
    # excluding campaigns with overlapping outcomes

    candidates = []

    total_labelled = len(labelled)

    for validation_date in campaign_dates[1:-1]:

        for test_date in campaign_dates[2:]:

            if test_date <= validation_date:

                continue

            train = labelled[

                labelled["end_date"] < validation_date

            ]

            validation = labelled[

                (labelled["start_date"] >= validation_date)

                & (labelled["end_date"] < test_date)

            ]

            internal_test = labelled[

                labelled["start_date"] >= test_date

            ]

            partitions = [

                train,

                validation,

                internal_test

            ]


            # Every partition must contain both classes

            valid_partitions = all(

                not partition.empty

                and partition[TARGET_COLUMN].nunique() == 2

                for partition in partitions

            )

            if not valid_partitions:

                continue


            # Require minimum positive observations

            minimum_positives = all(

                partition[TARGET_COLUMN].sum() >= 10

                for partition in partitions

            )

            if not minimum_positives:

                continue


            # Prefer approximately 60/20/20 proportions
            # while minimizing excluded observations

            retained_records = sum(

                len(partition)

                for partition in partitions

            )

            excluded_fraction = (

                total_labelled - retained_records

            ) / total_labelled

            proportions = np.array([

                len(train),

                len(validation),

                len(internal_test)

            ]) / retained_records

            desired_proportions = np.array([

                0.60,

                0.20,

                0.20

            ])

            deviation = np.abs(

                proportions - desired_proportions

            ).sum()

            score = deviation + 2 * excluded_fraction

            candidates.append(

                (

                    score,

                    validation_date,

                    test_date

                )

            )

    if not candidates:

        raise ValueError(

            "No valid chronological split was found. "
            "Campaign boundaries require review."

        )


    # Select the best available chronological boundaries

    _, validation_date, test_date = min(candidates)

    train = labelled[

        labelled["end_date"] < validation_date

    ].copy()

    validation = labelled[

        (labelled["start_date"] >= validation_date)

        & (labelled["end_date"] < test_date)

    ].copy()

    internal_test = labelled[

        labelled["start_date"] >= test_date

    ].copy()


    # Verify chronological separation

    if train["end_date"].max() >= validation["start_date"].min():

        raise ValueError(
            "Training and validation periods overlap."
        )

    if validation["end_date"].max() >= internal_test["start_date"].min():

        raise ValueError(
            "Validation and internal test periods overlap."
        )


    # Verify campaign separation

    train_campaigns = set(train["campaign_id"])

    validation_campaigns = set(
        validation["campaign_id"]
    )

    test_campaigns = set(
        internal_test["campaign_id"]
    )

    if (

        train_campaigns & validation_campaigns

        or train_campaigns & test_campaigns

        or validation_campaigns & test_campaigns

    ):

        raise ValueError(
            "Campaign overlap between partitions."
        )


    # Report excluded overlapping observations

    excluded_records = (

        total_labelled

        - len(train)

        - len(validation)

        - len(internal_test)

    )

    describe_partition(
        "TRAINING DATA",
        train
    )

    describe_partition(
        "VALIDATION DATA",
        validation
    )

    describe_partition(
        "INTERNAL TEST DATA",
        internal_test
    )

    print(
        f"\nExcluded overlapping offers: "
        f"{excluded_records:,}"
    )

    print(
        f"Unlabelled external offers: "
        f"{len(unlabelled):,}"
    )

    print("Temporal split validation: OK")

    return {

        "Train": train,

        "Validation": validation,

        "Internal Test": internal_test,

        "Unlabelled": unlabelled,

        "All Labelled": labelled

    }

# 11. FEATURE PREPROCESSING
def create_feature_preprocessor():


    # 11.1. Numerical preprocessing
    numerical_pipeline = Pipeline(

        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),

            (
                "scaler",
                StandardScaler()
            )

        ]

    )


    # 11.2. Categorical preprocessing
    categorical_pipeline = Pipeline(

        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "encoder",
                OneHotEncoder(

                    handle_unknown="ignore",

                    sparse_output=False

                )
            )

        ]

    )


    # 11.3. Combine preprocessing operations
    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),

            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )

        ],

        remainder="drop"

    )

    return preprocessor

# 12. MODEL DEFINITION
def create_models():

    models = {

        "Dummy Classifier": DummyClassifier(

            strategy="prior"

        ),

        "Logistic Regression": LogisticRegression(

          max_iter=1000,

          random_state=RANDOM_STATE

       ),

        "Random Forest": RandomForestClassifier(

            n_estimators=150,

            max_depth=10,

            min_samples_leaf=20,

            random_state=RANDOM_STATE,

            n_jobs=-1

        ),

        "Gradient Boosting": HistGradientBoostingClassifier(

            learning_rate=0.05,

            max_iter=150,

            max_leaf_nodes=15,

            min_samples_leaf=30,

            l2_regularization=1.0,

            early_stopping=False,

            random_state=RANDOM_STATE

        )

    }

    pipelines = {}

    for model_name, model in models.items():

        pipelines[model_name] = Pipeline(

            steps=[

                (
                    "preprocessor",
                    create_feature_preprocessor()
                ),

                (
                    "classifier",
                    model
                )

            ]

        )

    return pipelines

# 13. MODEL TRAINING AND SELECTION
# 13.1. Extract features and target
def separate_features_target(dataframe):

    X = dataframe[FEATURE_COLUMNS].copy()

    y = dataframe[TARGET_COLUMN].astype(int)

    return X, y


# 13.2. Train and compare candidate models
def train_models(partitions):

    print("\nMODEL TRAINING")

    X_train, y_train = separate_features_target(

        partitions["Train"]

    )

    X_validation, y_validation = separate_features_target(

        partitions["Validation"]

    )

    models = create_models()

    trained_models = {}

    validation_results = []

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        model.fit(
            X_train,
            y_train
        )

        probabilities = model.predict_proba(

            X_validation

        )[:, 1]


        # Average Precision is suitable for rare outcomes

        average_precision = average_precision_score(

            y_validation,

            probabilities

        )

        trained_models[model_name] = model

        validation_results.append({

            "model": model_name,

            "validation_average_precision":
                average_precision,

            "validation_baseline":
                y_validation.mean()

        })

        print(

            f"Validation Average Precision: "
            f"{average_precision:.6f}"

        )

    results = pd.DataFrame(

        validation_results

    ).sort_values(

        "validation_average_precision",

        ascending=False

    )

    print("\nVALIDATION MODEL COMPARISON")

    print(

        results.round(6).to_string(index=False)

    )


    # Select the model using validation data only

    best_model_name = results.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    print(

        f"\nSelected model: "
        f"{best_model_name}"

    )

    if best_model_name == "Dummy Classifier":

        print(

            "WARNING: Predictive models did not "
            "outperform the baseline on validation data."

        )

    return {

        "Models": trained_models,

        "Validation Results": results,

        "Best Model Name": best_model_name,

        "Best Model": best_model

    }


# 13.3. Refit the selected model for internal testing
def refit_internal_test_model(
    model_name,
    partitions
):

    print("\nINTERNAL TEST MODEL REFITTING")

    internal_test = partitions["Internal Test"]

    prediction_date = internal_test[
        "start_date"
    ].min()


    # Use all labelled outcomes available before
    # the first internal test campaign begins

    available_training_data = partitions[
        "All Labelled"
    ]

    available_training_data = (

        available_training_data[

            available_training_data["end_date"]

            < prediction_date

        ].copy()

    )

    X_train, y_train = separate_features_target(

        available_training_data

    )

    model = create_models()[model_name]

    model.fit(
        X_train,
        y_train
    )

    print(
        f"Refitting records: "
        f"{len(available_training_data):,}"
    )

    print(
        f"Internal test prediction cutoff: "
        f"{prediction_date.date()}"
    )

    return model


# 13.4. Generate internal test predictions
def predict_internal_test(
    model,
    partitions
):

    print("\nINTERNAL TEST PREDICTIONS")

    internal_test = partitions[
        "Internal Test"
    ].copy()

    probabilities = model.predict_proba(

        internal_test[FEATURE_COLUMNS]

    )[:, 1]

    internal_test["redemption_probability"] = (

        probabilities

    )

    print(

        f"Internal test predictions generated: "
        f"{len(internal_test):,}"

    )

    return internal_test


# 14. RECOMMENDATION ENGINE
# 14.1. Assess historical evidence availability
def assess_historical_evidence(row):

    historical_offers = row[
        "coupon_prior_offers"
    ]

    historical_redemptions = row[
        "coupon_prior_redemptions"
    ]

    if historical_offers == 0:

        return "No Historical Evidence"

    elif (

        historical_offers >= MINIMUM_HISTORICAL_OFFERS

        and historical_redemptions
        >= MINIMUM_HISTORICAL_REDEMPTIONS

    ):

        return "Higher Historical Support"

    else:

        return "Limited Historical Support"


# 14.2. Assess customer-coupon category affinity
def assess_category_affinity(row):

    spending_share = row[
        "category_spending_share"
    ]

    if spending_share >= 0.50:

        return "High Category Affinity"

    elif spending_share >= 0.20:

        return "Moderate Category Affinity"

    elif spending_share > 0:

        return "Low Category Affinity"

    else:

        return "No Observed Category Affinity"


# 14.3. Generate an explanatory recommendation message
def generate_recommendation_reason(row):

    reasons = []

    if row["category_spending_share"] >= 0.50:

        reasons.append(

            "Strong historical spending alignment"

        )

    elif row["category_spending_share"] >= 0.20:

        reasons.append(

            "Moderate historical spending alignment"

        )

    else:

        reasons.append(

            "Limited historical spending alignment"

        )

    if row["coupon_prior_offers"] == 0:

        reasons.append(

            "No completed-campaign coupon history"

        )

    elif (

        row["coupon_prior_offers"]
        >= MINIMUM_HISTORICAL_OFFERS

        and row["coupon_prior_redemptions"]
        >= MINIMUM_HISTORICAL_REDEMPTIONS

    ):

        reasons.append(

            "Higher historical coupon support"

        )

    else:

        reasons.append(

            "Limited historical coupon support"

        )

    if row["transaction_data_gap_days"] > 30:

        reasons.append(

            "Customer transaction history may be outdated"

        )

    return "; ".join(reasons)


# 14.4. Prioritize offers within each campaign
def generate_recommendations(

    predictions,

    selection_rate=DEFAULT_SELECTION_RATE,

    actionable=True

):

    if not 0 < selection_rate <= 1:

        raise ValueError(

            "Selection rate must be between 0 and 1."

        )

    recommendations = predictions.copy()


    # Validate predicted probabilities

    probabilities = recommendations[
        "redemption_probability"
    ]

    if (

        probabilities.isna().any()

        or not probabilities.between(0, 1).all()

    ):

        raise ValueError(
            "Invalid redemption probabilities."
        )


    # Rank offers within each campaign

    recommendations = recommendations.sort_values(

        [

            "campaign_id",

            "redemption_probability",

            "coupon_prior_offers",

            "id"

        ],

        ascending=[

            True,

            False,

            False,

            True

        ]

    )

    recommendations["campaign_rank"] = (

        recommendations.groupby("campaign_id")

        .cumcount() + 1

    )


    # Determine the number of offers per campaign

    recommendations["campaign_offer_count"] = (

        recommendations.groupby("campaign_id")

        ["id"]

        .transform("count")

    )


    # Calculate the campaign-specific selection budget

    recommendations["selection_budget"] = (

        np.ceil(

            recommendations["campaign_offer_count"]

            * selection_rate

        ).astype(int)

    )


    # Rank offers for each customer within a campaign

    recommendations["customer_offer_rank"] = (

        recommendations.groupby(

            [
                "campaign_id",
                "customer_id"
            ]

        )

        .cumcount() + 1

    )


    # Generate evidence and affinity descriptions

    recommendations["historical_evidence"] = (

        recommendations.apply(

            assess_historical_evidence,

            axis=1

        )

    )

    recommendations["category_affinity"] = (

        recommendations.apply(

            assess_category_affinity,

            axis=1

        )

    )


    # Select offers according to the available budget

    recommendations["selected"] = (

        recommendations["campaign_rank"]

        <= recommendations["selection_budget"]

    )

    if not actionable:

        recommendations["selected"] = False


    # Assign recommendation priorities

    conditions = [

        recommendations["selected"]

        & (

            recommendations["historical_evidence"]

            == "Higher Historical Support"

        ),

        recommendations["selected"]

    ]

    priority_labels = [

        "Priority Offer",

        "Priority Offer - Review Evidence"

    ]

    recommendations["recommendation_priority"] = (

        np.select(

            conditions,

            priority_labels,

            default="Not Prioritized"

        )

    )

    if not actionable:

        recommendations["recommendation_priority"] = (

            "Insufficient Model Evidence"

        )


    # Generate explanatory messages

    recommendations["recommendation_reason"] = (

        recommendations.apply(

            generate_recommendation_reason,

            axis=1

        )

    )

    recommendations["redemption_probability_pct"] = (

        recommendations["redemption_probability"]

        * 100

    )

    return recommendations


# 14.5. Predict offers with unknown outcomes
def predict_unlabelled_offers(
    model_name,
    partitions
):

    print("\nUNLABELLED OFFER PREDICTIONS")

    labelled = partitions["All Labelled"]

    unlabelled = partitions["Unlabelled"].copy()

    if unlabelled.empty:

        raise ValueError(
            "No unlabelled offers available."
        )


    # Use only outcomes available before the earliest
    # unlabelled campaign starts

    prediction_cutoff = unlabelled[
        "start_date"
    ].min()

    available_training_data = labelled[

        labelled["end_date"] < prediction_cutoff

    ].copy()

    if (

        available_training_data.empty

        or available_training_data[
            TARGET_COLUMN
        ].nunique() < 2

    ):

        raise ValueError(

            "Insufficient completed labelled campaigns "
            "for unlabelled offer predictions."

        )

    X_train, y_train = separate_features_target(

        available_training_data

    )

    final_model = create_models()[model_name]

    final_model.fit(

        X_train,

        y_train

    )

    probabilities = final_model.predict_proba(

        unlabelled[FEATURE_COLUMNS]

    )[:, 1]

    unlabelled["redemption_probability"] = (

        probabilities

    )

    print(

        f"Final model training records: "
        f"{len(available_training_data):,}"

    )

    print(

        f"Final model training cutoff: "
        f"{prediction_cutoff.date()}"

    )

    print(

        f"Unlabelled predictions generated: "
        f"{len(unlabelled):,}"

    )

    return final_model, unlabelled


# 14.6. Summarize commercial recommendations
def summarize_recommendations(recommendations):

    print("\nRECOMMENDATION SUMMARY")

    summary = (

        recommendations.groupby(

            "recommendation_priority"

        )

        .agg(

            total_offers=(
                "id",
                "count"
            ),

            average_predicted_probability=(

                "redemption_probability",

                "mean"

            )

        )

        .reset_index()

    )

    summary["average_predicted_probability"] = (

        summary["average_predicted_probability"]

        * 100

    )

    print(

        summary.round(4).to_string(index=False)

    )

    selected = recommendations[

        recommendations["selected"]

    ]

    print(

        f"\nTotal available offers: "
        f"{len(recommendations):,}"

    )

    print(

        f"Prioritized offers: "
        f"{len(selected):,}"

    )

    print(

        f"Prioritized customers: "
        f"{selected['customer_id'].nunique():,}"

    )

    print("\nHistorical evidence distribution:")

    print(

        recommendations["historical_evidence"]

        .value_counts()

        .to_string()

    )


    # Display the highest-scoring offers

    display_columns = [

        "customer_id",

        "campaign_id",

        "coupon_id",

        "redemption_probability_pct",

        "category_spending_share",

        "historical_evidence",

        "recommendation_priority"

    ]

    top_recommendations = (

        recommendations.sort_values(

            "redemption_probability",

            ascending=False

        )

        [display_columns]

        .head(20)

    )

    print("\nHighest-scoring offers:")

    print(

        top_recommendations.round(4)

        .to_string(index=False)

    )

    return summary

# 15. FINAL MODEL VERIFICATION
def verify_modelling_results(
    modelling_data,
    partitions,
    internal_predictions,
    recommendations
):

    print("\nFINAL MODEL VERIFICATION")

    expected_internal_predictions = len(

        partitions["Internal Test"]

    )

    expected_external_predictions = len(

        partitions["Unlabelled"]

    )

    checks = {

        "Unique modelling offer identifiers":

            not modelling_data["id"].duplicated().any(),

        "All predictive features available":

            set(FEATURE_COLUMNS).issubset(

                modelling_data.columns

            ),

        "Target excluded from predictive features":

            TARGET_COLUMN not in FEATURE_COLUMNS,

        "Identifiers excluded from predictive features":

            not set([

                "id",

                "customer_id",

                "coupon_id",

                "campaign_id"

            ]).intersection(FEATURE_COLUMNS),

        "Internal prediction count":

            len(internal_predictions)

            == expected_internal_predictions,

        "External prediction count":

            len(recommendations)

            == expected_external_predictions,

        "Unique external predictions":

            not recommendations["id"].duplicated().any(),

        "Valid internal probabilities":

            internal_predictions["redemption_probability"]

            .between(0, 1).all(),

        "Valid external probabilities":

            recommendations["redemption_probability"]

            .between(0, 1).all(),

        "Unknown external outcomes preserved":

            recommendations[TARGET_COLUMN]

            .isna().all()

    }

    for check_name, result in checks.items():

        status = "OK" if result else "FAILED"

        print(f"{check_name}: {status}")

        if not result:

            raise ValueError(

                f"Verification failed: {check_name}"

            )

    print("\nFinal modelling verification: OK")

# 16. MAIN EXECUTION
def main():

    print(

        "\nPREDICTIVE MODELLING STARTED"

    )


    # 16.1. Connect to the relational database
    connection = connect_database()

    try:


        # 16.2. Load modelling datasets
        datasets = load_modelling_data(

            connection

        )

        offers = datasets["Offers"]

        inspect_target(offers)


        # 16.3. Construct customer features
        customer_features = create_customer_features(

            datasets["Customer History"],

            datasets["Observation Period"]

        )


        # 16.4. Construct campaign features
        offers = create_campaign_features(

            offers

        )


        # 16.5. Construct coupon features
        coupon_features = create_coupon_features(

            datasets["Coupon Products"]

        )


        # 16.6. Load historical product preferences
        preferences = load_historical_category_preferences(

            connection

        )


        # 16.7. Construct customer-coupon affinity
        affinity_features = create_affinity_features(

            offers,

            datasets["Coupon Products"],

            coupon_features,

            customer_features,

            preferences

        )

    finally:

        connection.close()


    # 16.8. Construct historical outcome features
    historical_features = (

        create_historical_performance_features(

            offers

        )

    )


    # 16.9. Integrate predictive features
    modelling_data = integrate_features(

        offers,

        customer_features,

        coupon_features,

        affinity_features,

        historical_features

    )


    # 16.10. Create chronological partitions
    partitions = create_temporal_split(

        modelling_data

    )


    # 16.11. Train and select candidate models
    training_results = train_models(

        partitions

    )

    best_model_name = training_results[

        "Best Model Name"

    ]


    # 16.12. Refit the selected model for internal testing
    internal_model = refit_internal_test_model(

        best_model_name,

        partitions

    )


    # 16.13. Generate internal test predictions
    internal_predictions = predict_internal_test(

        internal_model,

        partitions

    )


    # 16.14. Generate predictions for unlabelled offers
    final_model, external_predictions = (

        predict_unlabelled_offers(

            best_model_name,

            partitions

        )

    )


    # 16.15. Generate commercial recommendations
    recommendations = generate_recommendations(

        external_predictions,

        selection_rate=DEFAULT_SELECTION_RATE,

        actionable=best_model_name != "Dummy Classifier"

    )

    recommendation_summary = summarize_recommendations(

        recommendations

    )


    # 16.16. Verify final modelling outputs
    verify_modelling_results(

        modelling_data,

        partitions,

        internal_predictions,

        recommendations

    )

    print(

        "\nPREDICTIVE MODELLING COMPLETED"

    )

    return {

        "Modelling Data": modelling_data,

        "Partitions": partitions,

        "Training Results": training_results,

        "Internal Model": internal_model,

        "Internal Predictions": internal_predictions,

        "Final Model": final_model,

        "Recommendations": recommendations,

        "Recommendation Summary": recommendation_summary

    }


if __name__ == "__main__":

    main()
