import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from database import (
    connect_database,
    get_overall_performance,
    get_campaign_performance,
    get_campaign_type_performance,
    get_customer_behaviour,
    get_demographic_performance,
    get_coupon_performance,
    get_customer_preferences,
    get_monthly_trends,
    get_segment_campaign_performance,
    get_pre_campaign_behaviour
)

# 1. VISUALIZATION CONFIGURATION
# 1.1. Define visualization colours
PRIMARY_COLOR = "#315C83"
SECONDARY_COLOR = "#D49A52"
POSITIVE_COLOR = "#39856B"
NEUTRAL_COLOR = "#A5ABB3"

CAMPAIGN_COLORS = {
    "X": PRIMARY_COLOR,
    "Y": SECONDARY_COLOR
}


# 1.2. Configure visualization settings
def configure_visualizations():

    sns.set_theme(
        style="whitegrid",
        context="notebook"
    )

    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.titleweight"] = "bold"

    print("Visualization settings configured successfully.")


# 2. DATA LOADING
def load_analysis_data(connection):

    print("\nDATA LOADING")

    datasets = {
        "Overall Performance":
            get_overall_performance(connection),

        "Campaign Performance":
            get_campaign_performance(connection),

        "Campaign Type Performance":
            get_campaign_type_performance(connection),

        "Customer Behaviour":
            get_customer_behaviour(connection),

        "Coupon Performance":
            get_coupon_performance(connection),

        "Customer Preferences":
            get_customer_preferences(connection),

        "Monthly Trends":
            get_monthly_trends(connection),

        "Pre-Campaign Behaviour":
            get_pre_campaign_behaviour(connection)
    }


    # 2.1. Load demographic performance
    demographic_segments = [
        "age_range",
        "marital_status",
        "income_bracket",
        "family_size",
        "no_of_children",
        "rented"
    ]

    demographic_performance = {}
    segment_campaign_performance = {}

    for segment in demographic_segments:

        demographic_performance[segment] = (
            get_demographic_performance(
                connection,
                segment
            )
        )

        segment_campaign_performance[segment] = (
            get_segment_campaign_performance(
                connection,
                segment
            )
        )

    datasets["Demographic Performance"] = (
        demographic_performance
    )

    datasets["Segment Campaign Performance"] = (
        segment_campaign_performance
    )


    # 2.2. Load combined age and income performance
    query = """
        SELECT
            d.age_range,
            d.income_bracket,
            COUNT(DISTINCT o.customer_id) AS unique_customers,
            COUNT(*) AS total_offers,
            SUM(o.redemption_status) AS redeemed_offers,
            100.0 * AVG(o.redemption_status)
                AS redemption_rate
        FROM campaign_offers AS o
        INNER JOIN customer_demographics AS d
            ON o.customer_id = d.customer_id
        WHERE o.data_source = 'train'
        GROUP BY
            d.age_range,
            d.income_bracket;
    """

    datasets["Age Income Performance"] = (
        pd.read_sql_query(query, connection)
    )


    # 2.3. Load transaction observation boundaries
    query = """
        SELECT
            MIN(date) AS first_date,
            MAX(date) AS last_date
        FROM transactions;
    """

    datasets["Observation Period"] = (
        pd.read_sql_query(query, connection)
    )


    # 2.4. Verify loaded datasets
    for dataset_name, data in datasets.items():

        if isinstance(data, dict):

            print(
                f"{dataset_name}: "
                f"{len(data)} demographic dimensions loaded."
            )

        else:

            print(
                f"{dataset_name}: "
                f"{len(data):,} rows loaded."
            )

    return datasets


# 3. DESCRIPTIVE STATISTICS
# 3.1. Overall redemption statistics
def analyse_overall_performance(datasets):

    print("\nOVERALL REDEMPTION STATISTICS")

    overall = datasets["Overall Performance"]

    total_offers = int(
        overall["total_offers"].iloc[0]
    )

    redeemed = int(
        overall["redeemed_offers"].iloc[0]
    )

    not_redeemed = int(
        overall["not_redeemed"].iloc[0]
    )

    redemption_rate = (
        redeemed / total_offers
    ) * 100

    non_redemption_rate = (
        not_redeemed / total_offers
    ) * 100

    print(f"Total offers: {total_offers:,}")
    print(f"Redeemed offers: {redeemed:,}")
    print(f"Not redeemed: {not_redeemed:,}")

    print(
        f"Redemption rate: "
        f"{redemption_rate:.2f}%"
    )

    print(
        f"Non-redemption rate: "
        f"{non_redemption_rate:.2f}%"
    )

    if redeemed > 0:

        imbalance_ratio = not_redeemed / redeemed

        print(
            f"Class imbalance ratio: "
            f"{imbalance_ratio:.2f}:1"
        )

    print(
        f"Majority-class baseline accuracy: "
        f"{max(redemption_rate, non_redemption_rate):.2f}%"
    )


# 3.2. Customer descriptive statistics
def analyse_customer_statistics(datasets):

    print("\n--- CUSTOMER DESCRIPTIVE STATISTICS ---")

    customers = datasets["Customer Behaviour"]

    numerical_columns = [
        "transaction_records",
        "shopping_days",
        "total_spending",
        "average_record_value",
        "unique_products",
        "unique_categories",
        "total_coupon_discount"
    ]

    statistics = customers[
        numerical_columns
    ].describe().T

    print(statistics.round(2).to_string())

    print(
        f"\nTotal customer profiles: "
        f"{len(customers):,}"
    )

    print(
        f"Median customer spending: "
        f"{customers['total_spending'].median():,.2f}"
    )

    print(
        f"Mean customer spending: "
        f"{customers['total_spending'].mean():,.2f}"
    )

    print(
        f"Spending skewness: "
        f"{customers['total_spending'].skew():.2f}"
    )

# 3.3. Campaign descriptive statistics
def analyse_campaign_statistics(datasets):

    print("\nCAMPAIGN DESCRIPTIVE STATISTICS")

    campaigns = datasets["Campaign Performance"].copy()

    campaigns["redemption_rate"] = (
        100
        * campaigns["redeemed_offers"]
        / campaigns["total_offers"]
    )

    numerical_columns = [
        "total_offers",
        "redeemed_offers",
        "redemption_rate"
    ]

    print(
        campaigns[numerical_columns]
        .describe()
        .T
        .round(2)
        .to_string()
    )

    best_campaign = campaigns.loc[
        campaigns["redemption_rate"].idxmax()
    ]

    print(
        f"\nHighest observed redemption rate: "
        f"Campaign {best_campaign['campaign_id']}"
    )

    print(
        f"Redemption rate: "
        f"{best_campaign['redemption_rate']:.2f}%"
    )

    print(
        f"Number of offers: "
        f"{best_campaign['total_offers']:,}"
    )

# 3.4. Coupon descriptive statistics
def analyse_coupon_statistics(datasets):

    print("\nCOUPON DESCRIPTIVE STATISTICS")

    coupons = datasets["Coupon Performance"].copy()

    coupons["redemption_rate"] = (
        100
        * coupons["redeemed_offers"]
        / coupons["total_offers"]
    )

    numerical_columns = [
        "total_campaigns",
        "unique_customers",
        "total_offers",
        "redeemed_offers",
        "redemption_rate"
    ]

    print(
        coupons[numerical_columns]
        .describe()
        .T
        .round(2)
        .to_string()
    )

    zero_redemption = (
        coupons["redeemed_offers"] == 0
    ).sum()

    positive_redemption = (
        coupons["redeemed_offers"] > 0
    ).sum()

    print(f"\nTotal evaluated coupons: {len(coupons):,}")

    print(
        f"Coupons without observed redemptions: "
        f"{zero_redemption:,}"
    )

    print(
        f"Coupons with observed redemptions: "
        f"{positive_redemption:,}"
    )

# 4. FEATURE RELATIONSHIP ANALYSIS
def analyse_feature_relationships(datasets):

    print("\nFEATURE RELATIONSHIP ANALYSIS")

    customers = datasets["Customer Behaviour"]

    numerical_columns = [
        "transaction_records",
        "shopping_days",
        "total_spending",
        "average_record_value",
        "unique_products",
        "unique_categories",
        "total_coupon_discount"
    ]


    # 4.1. Pearson correlation matrix
    pearson_matrix = customers[
        numerical_columns
    ].corr(method="pearson")

    print("\nPearson correlation matrix:")

    print(
        pearson_matrix.round(3).to_string()
    )


    # 4.2. Spearman correlation matrix
    spearman_matrix = customers[
        numerical_columns
    ].corr(method="spearman")

    print("\nSpearman correlation matrix:")

    print(
        spearman_matrix.round(3).to_string()
    )


    # 4.3. Identify highly correlated feature pairs
    upper_triangle = np.triu(
        np.ones(
            pearson_matrix.shape,
            dtype=bool
        ),
        k=1
    )

    correlation_pairs = (
        pearson_matrix
        .where(upper_triangle)
        .stack()
    )

    high_correlations = correlation_pairs[
        correlation_pairs.abs() >= 0.80
    ]

    print("\nHighly correlated feature pairs:")

    if high_correlations.empty:

        print(
            "No feature pairs reached "
            "the correlation threshold."
        )

    else:

        for feature_pair, correlation in (
            high_correlations.items()
        ):

            feature_1, feature_2 = feature_pair

            print(
                f"{feature_1} and {feature_2}: "
                f"{correlation:.3f}"
            )

    return pearson_matrix, spearman_matrix


# 5. CAMPAIGN INTELLIGENCE VISUALIZATIONS
# 5.1. Chart 01 - Coupon redemption distribution
def plot_redemption_distribution(datasets):

    overall = datasets["Overall Performance"]

    total_offers = int(
        overall["total_offers"].iloc[0]
    )

    counts = [
        int(overall["not_redeemed"].iloc[0]),
        int(overall["redeemed_offers"].iloc[0])
    ]

    labels = [
        "Not Redeemed",
        "Redeemed"
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        labels,
        counts,
        color=[
            NEUTRAL_COLOR,
            POSITIVE_COLOR
        ],
        width=0.55
    )

    for bar, count in zip(bars, counts):

        percentage = (
            count / total_offers
        ) * 100

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total_offers * 0.015,
            f"{count:,}\n({percentage:.2f}%)",
            ha="center",
            fontweight="bold"
        )

    ax.set_title(
        "Coupon Redemption Distribution"
    )

    ax.set_xlabel("Redemption Outcome")
    ax.set_ylabel("Number of Offers")

    ax.set_ylim(
        0,
        max(counts) * 1.20
    )

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 5.2. Chart 02 - Individual campaign performance
def plot_campaign_performance(datasets):

    campaigns = datasets[
        "Campaign Performance"
    ].copy()

    campaigns["redemption_rate"] = (
        100
        * campaigns["redeemed_offers"]
        / campaigns["total_offers"]
    )

    campaigns = campaigns.sort_values(
        "redemption_rate",
        ascending=True
    )

    campaigns["campaign_label"] = (
        "Campaign "
        + campaigns["campaign_id"].astype(str)
    )

    colors = campaigns[
        "campaign_type"
    ].map(CAMPAIGN_COLORS)

    fig, ax = plt.subplots(figsize=(13, 9))

    bars = ax.barh(
        campaigns["campaign_label"],
        campaigns["redemption_rate"],
        color=colors
    )

    overall = datasets["Overall Performance"]

    baseline = (
        100
        * overall["redeemed_offers"].iloc[0]
        / overall["total_offers"].iloc[0]
    )

    ax.axvline(
        baseline,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall baseline: {baseline:.2f}%"
    )

    for bar, rate, offers in zip(
        bars,
        campaigns["redemption_rate"],
        campaigns["total_offers"]
    ):

        ax.text(
            rate + 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.2f}% | n={offers:,}",
            va="center",
            fontsize=9
        )

    ax.set_title(
        "Individual Campaign Redemption Performance"
    )

    ax.set_xlabel("Redemption Rate (%)")
    ax.set_ylabel("Campaign")

    ax.set_xlim(
        0,
        campaigns["redemption_rate"].max() * 1.40
    )

    ax.legend(loc="lower right")

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 5.3. Chart 03 - Campaign type performance
def plot_campaign_type_performance(datasets):

    campaign_types = datasets[
        "Campaign Type Performance"
    ].copy()

    campaign_types["redemption_rate"] = (
        100
        * campaign_types["redeemed_offers"]
        / campaign_types["total_offers"]
    )

    campaign_types["not_redeemed_rate"] = (
        100 - campaign_types["redemption_rate"]
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        campaign_types["campaign_type"],
        campaign_types["redemption_rate"],
        color=campaign_types[
            "campaign_type"
        ].map(CAMPAIGN_COLORS),
        width=0.50
    )

    for bar, rate, offers, redeemed in zip(
        bars,
        campaign_types["redemption_rate"],
        campaign_types["total_offers"],
        campaign_types["redeemed_offers"]
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.035,
            f"{rate:.2f}%\n"
            f"{redeemed:,} / {offers:,}",
            ha="center",
            fontweight="bold"
        )

    ax.set_title(
        "Aggregate Performance by Campaign Type"
    )

    ax.set_xlabel("Campaign Type")
    ax.set_ylabel("Redemption Rate (%)")

    ax.set_ylim(
        0,
        campaign_types["redemption_rate"].max() * 1.35
    )

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig

# 6. CUSTOMER INTELLIGENCE VISUALIZATIONS
# 6.1. Chart 04 - Customer spending distribution
def plot_customer_spending_distribution(datasets):

    customers = datasets["Customer Behaviour"]

    mean_spending = customers[
        "total_spending"
    ].mean()

    median_spending = customers[
        "total_spending"
    ].median()

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.histplot(
        data=customers,
        x="total_spending",
        bins=35,
        kde=True,
        color=PRIMARY_COLOR,
        ax=ax
    )

    ax.axvline(
        mean_spending,
        color=SECONDARY_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean_spending:,.0f}"
    )

    ax.axvline(
        median_spending,
        color=POSITIVE_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Median: {median_spending:,.0f}"
    )

    ax.set_title(
        "Distribution of Historical Customer Spending"
    )

    ax.set_xlabel(
        "Total Recorded Spending (Original Units)"
    )

    ax.set_ylabel("Number of Customers")

    ax.ticklabel_format(
        style="plain",
        axis="x"
    )

    ax.legend()

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 6.2. Chart 05 - Customer purchasing behaviour
def plot_customer_purchasing_behaviour(datasets):

    customers = datasets[
        "Customer Behaviour"
    ].copy()

    correlation = customers[
        "shopping_days"
    ].corr(
        customers["total_spending"]
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.scatterplot(
        data=customers,
        x="shopping_days",
        y="total_spending",
        hue="unique_categories",
        palette="viridis",
        alpha=0.65,
        s=45,
        ax=ax
    )

    sns.regplot(
        data=customers,
        x="shopping_days",
        y="total_spending",
        scatter=False,
        ci=None,
        color=SECONDARY_COLOR,
        ax=ax
    )

    ax.text(
        0.03,
        0.95,
        f"Pearson correlation: {correlation:.3f}",
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "facecolor": "white",
            "alpha": 0.85,
            "edgecolor": "none"
        }
    )

    ax.set_title(
        "Customer Shopping Frequency and Spending"
    )

    ax.set_xlabel("Distinct Shopping Days")

    ax.set_ylabel(
        "Total Recorded Spending (Original Units)"
    )

    ax.ticklabel_format(
        style="plain",
        axis="y"
    )

    ax.legend(
        title="Unique Categories"
    )

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 6.3. Chart 06 - Demographic redemption patterns
def plot_demographic_heatmap(datasets):

    demographic = datasets[
        "Age Income Performance"
    ].copy()

    age_order = [
        "18-25",
        "26-35",
        "36-45",
        "46-55",
        "56-70",
        "70+"
    ]

    income_order = list(
        range(1, 13)
    )

    rates = demographic.pivot(
        index="age_range",
        columns="income_bracket",
        values="redemption_rate"
    )

    offers = demographic.pivot(
        index="age_range",
        columns="income_bracket",
        values="total_offers"
    )

    customers = demographic.pivot(
        index="age_range",
        columns="income_bracket",
        values="unique_customers"
    )

    rates = rates.reindex(
        index=age_order,
        columns=income_order
    )

    offers = offers.reindex(
        index=age_order,
        columns=income_order
    )

    customers = customers.reindex(
        index=age_order,
        columns=income_order
    )


    # Suppress cells with limited observed support

    minimum_offers = 100
    minimum_customers = 10

    mask = (
        rates.isna()
        | (offers < minimum_offers)
        | (customers < minimum_customers)
    )

    fig, ax = plt.subplots(figsize=(14, 7))

    sns.heatmap(
        rates,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=0.5,
        vmin=0,
        cbar_kws={
            "label": "Redemption Rate (%)"
        },
        ax=ax
    )

    ax.set_title(
        "Coupon Redemption by Age and Income Bracket"
    )

    ax.set_xlabel("Income Bracket")
    ax.set_ylabel("Age Range")

    fig.text(
        0.5,
        0.015,
        "Blank cells indicate missing observations "
        "or fewer than 100 offers or 10 customers.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    return fig


# 7. COUPON AND PRODUCT INTELLIGENCE
# 7.1. Chart 07 - Coupon performance and reliability
def plot_coupon_performance(datasets):

    coupons = datasets[
        "Coupon Performance"
    ].copy()

    coupons["redemption_rate"] = (
        100
        * coupons["redeemed_offers"]
        / coupons["total_offers"]
    )

    overall = datasets["Overall Performance"]

    baseline = (
        100
        * overall["redeemed_offers"].iloc[0]
        / overall["total_offers"].iloc[0]
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    sns.scatterplot(
        data=coupons,
        x="total_offers",
        y="redemption_rate",
        size="redeemed_offers",
        hue="total_campaigns",
        sizes=(15, 250),
        palette="viridis",
        alpha=0.65,
        ax=ax
    )

    ax.axhline(
        baseline,
        color=SECONDARY_COLOR,
        linestyle="--",
        linewidth=1.5,
        label=f"Overall baseline: {baseline:.2f}%"
    )

    top_coupons = coupons.nlargest(
        5,
        "redemption_rate"
    )

    for _, coupon in top_coupons.iterrows():

        ax.annotate(
            str(int(coupon["coupon_id"])),
            (
                coupon["total_offers"],
                coupon["redemption_rate"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

    ax.set_xscale("log")

    ax.set_title(
        "Coupon Redemption Performance and Evidence Volume"
    )

    ax.set_xlabel(
        "Number of Offers (Log Scale)"
    )

    ax.set_ylabel(
        "Redemption Rate (%)"
    )

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 7.2. Chart 08 - Customer product preferences
def plot_customer_preferences(datasets):

    preferences = datasets[
        "Customer Preferences"
    ].copy()

    customers = datasets[
        "Customer Behaviour"
    ].copy()


    # Select five high-spending customers
    selected_customers = (
        customers
        .nlargest(5, "total_spending")
        ["customer_id"]
        .tolist()
    )

    selected_preferences = preferences[
        preferences["customer_id"].isin(
            selected_customers
        )
    ].copy()


    # Identify the five largest product categories
    top_categories = (
        selected_preferences
        .groupby("category")["category_spending"]
        .sum()
        .nlargest(5)
        .index
        .tolist()
    )


    # Combine remaining categories
    selected_preferences["category_group"] = (
        selected_preferences["category"].apply(
            lambda category:
                category
                if category in top_categories
                else "Other"
        )
    )


    # Create the customer-category matrix
    preference_matrix = (
        selected_preferences.pivot_table(
            index="customer_id",
            columns="category_group",
            values="category_spending",
            aggfunc="sum",
            fill_value=0
        )
    )

    preference_matrix = (
        preference_matrix.reindex(
            selected_customers
        )
    )


    # Convert recorded spending to percentage shares
    customer_totals = preference_matrix.sum(
        axis=1
    )

    percentage_matrix = (
        preference_matrix.div(
            customer_totals.replace(0, np.nan),
            axis=0
        ) * 100
    )

    percentage_matrix = (
        percentage_matrix.fillna(0)
    )

    category_order = [
        category
        for category in top_categories + ["Other"]
        if category in percentage_matrix.columns
    ]

    percentage_matrix = percentage_matrix[
        category_order
    ]

    percentage_matrix.index = [
        f"Customer {customer_id}"
        for customer_id in percentage_matrix.index
    ]

    fig, ax = plt.subplots(figsize=(13, 7))

    percentage_matrix.plot(
        kind="barh",
        stacked=True,
        colormap="tab20",
        width=0.65,
        ax=ax
    )

    ax.set_title(
        "Product Category Preferences of Selected Customers"
    )

    ax.set_xlabel(
        "Share of Recorded Customer Spending (%)"
    )

    ax.set_ylabel("Customer")

    ax.set_xlim(0, 100)

    ax.invert_yaxis()

    ax.legend(
        title="Product Category",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 8. TEMPORAL INTELLIGENCE
# 8.1. Chart 09 - Monthly purchasing trends
def plot_monthly_trends(datasets):

    monthly = datasets[
        "Monthly Trends"
    ].copy()

    observation = datasets[
        "Observation Period"
    ]

    first_date = pd.Timestamp(
        observation["first_date"].iloc[0]
    )

    last_date = pd.Timestamp(
        observation["last_date"].iloc[0]
    )

    monthly["month"] = pd.to_datetime(
        monthly["month"],
        format="%Y-%m"
    )

    monthly["month_end"] = (
        monthly["month"]
        + pd.offsets.MonthEnd(0)
    )


    # Identify boundary months with incomplete coverage

    monthly["complete_month"] = (
        (monthly["month"] >= first_date)
        & (monthly["month_end"] <= last_date)
    )

    complete_months = monthly[
        monthly["complete_month"]
    ]

    incomplete_months = monthly[
        ~monthly["complete_month"]
    ]

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(
        complete_months["month"],
        complete_months["total_spending"],
        color=PRIMARY_COLOR,
        marker="o",
        linewidth=2,
        label="Complete boundary coverage"
    )

    ax.scatter(
        incomplete_months["month"],
        incomplete_months["total_spending"],
        color=SECONDARY_COLOR,
        marker="X",
        s=110,
        label="Incomplete boundary month",
        zorder=5
    )

    for _, month in incomplete_months.iterrows():

        ax.annotate(
            "Partial month",
            (
                month["month"],
                month["total_spending"]
            ),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    ax.set_title(
        "Monthly Recorded Purchasing Trends"
    )

    ax.set_xlabel("Month")

    ax.set_ylabel(
        "Total Recorded Spending (Original Units)"
    )

    ax.ticklabel_format(
        style="plain",
        axis="y"
    )

    ax.legend()

    fig.autofmt_xdate()

    sns.despine(ax=ax)

    fig.tight_layout()

    return fig


# 9. CONVERSION PARADOX ANALYSIS
# 9.1. Prepare segment comparison data
def prepare_segment_comparison(datasets):

    segment_results = datasets[
        "Segment Campaign Performance"
    ]

    comparisons = []

    for dimension, performance in (
        segment_results.items()
    ):

        performance = performance.copy()

        performance["redemption_rate"] = (
            100
            * performance["redeemed_offers"]
            / performance["total_offers"]
        )

        rates = performance.pivot(
            index="segment",
            columns="campaign_type",
            values="redemption_rate"
        )

        offers = performance.pivot(
            index="segment",
            columns="campaign_type",
            values="total_offers"
        )

        redemptions = performance.pivot(
            index="segment",
            columns="campaign_type",
            values="redeemed_offers"
        )

        customer_counts = performance.pivot(
            index="segment",
            columns="campaign_type",
            values="unique_customers"
        )

        if not {"X", "Y"}.issubset(rates.columns):

            continue

        rates = rates.dropna(
            subset=["X", "Y"]
        )

        for segment, row in rates.iterrows():

            rate_x = row["X"]
            rate_y = row["Y"]

            difference = rate_y - rate_x

            if np.isclose(rate_x, rate_y):

                higher_rate = "Equal"

            elif rate_y > rate_x:

                higher_rate = "Y"

            else:

                higher_rate = "X"

            comparisons.append({
                "dimension": dimension,
                "segment": segment,
                "rate_x": rate_x,
                "rate_y": rate_y,
                "offers_x": offers.loc[segment, "X"],
                "offers_y": offers.loc[segment, "Y"],
                "redeemed_x":
                    redemptions.loc[segment, "X"],
                "redeemed_y":
                    redemptions.loc[segment, "Y"],
                "customers_x":
                    customer_counts.loc[segment, "X"],
                "customers_y":
                    customer_counts.loc[segment, "Y"],
                "difference_pp": difference,
                "higher_observed_rate": higher_rate
            })

    return pd.DataFrame(comparisons)


# 9.2. Identify descriptive performance reversals
def analyse_conversion_paradox(datasets):

    print("\n--- CONVERSION PARADOX ANALYSIS ---")

    comparison = prepare_segment_comparison(
        datasets
    )

    overall = datasets[
        "Campaign Type Performance"
    ].copy()

    overall["redemption_rate"] = (
        100
        * overall["redeemed_offers"]
        / overall["total_offers"]
    )

    overall_rates = overall.set_index(
        "campaign_type"
    )["redemption_rate"]

    if np.isclose(
        overall_rates["X"],
        overall_rates["Y"]
    ):

        global_winner = "Equal"

    else:

        global_winner = overall_rates.idxmax()

    print(
        f"Global campaign type with higher rate: "
        f"{global_winner}"
    )

    print(
        f"Type X redemption rate: "
        f"{overall_rates['X']:.4f}%"
    )

    print(
        f"Type Y redemption rate: "
        f"{overall_rates['Y']:.4f}%"
    )

    if global_winner == "Equal":

        reversals = comparison.iloc[0:0].copy()

    else:

        reversals = comparison[
            (comparison["higher_observed_rate"]
                != global_winner)
            & (comparison["higher_observed_rate"]
                != "Equal")
        ].copy()

    reversals = reversals.sort_values(
        "difference_pp",
        key=lambda values: values.abs(),
        ascending=False
    )

    print(
        f"\nTotal demographic comparisons: "
        f"{len(comparison)}"
    )

    print(
        f"Observed performance reversals: "
        f"{len(reversals)}"
    )

    if reversals.empty:

        print(
            "No descriptive performance reversals "
            "were identified."
        )

    else:

        columns = [
            "dimension",
            "segment",
            "rate_x",
            "rate_y",
            "offers_x",
            "offers_y",
            "redeemed_x",
            "redeemed_y",
            "difference_pp",
            "higher_observed_rate"
        ]

        print(
            reversals[columns]
            .round(4)
            .to_string(index=False)
        )

    print(
        "\nInterpretation: observed differences "
        "do not establish causal campaign effects."
    )

    return comparison, reversals


# 9.3. Chart 10 - The Conversion Paradox
def plot_conversion_paradox(datasets):

    comparison = prepare_segment_comparison(
        datasets
    )

    overall = datasets[
        "Campaign Type Performance"
    ].copy()

    overall["redemption_rate"] = (
        100
        * overall["redeemed_offers"]
        / overall["total_offers"]
    )

    overall_rates = overall.set_index(
        "campaign_type"
    )["redemption_rate"]


    # Select all age groups

    age_comparison = comparison[
        comparison["dimension"] == "age_range"
    ].copy()

    age_comparison["label"] = (
        "Age: "
        + age_comparison["segment"].astype(str)
    )


    # Include other segments showing reversals

    if np.isclose(
        overall_rates["X"],
        overall_rates["Y"]
    ):

        other_reversals = comparison.iloc[0:0].copy()

    else:

        global_winner = overall_rates.idxmax()

        other_reversals = comparison[
            (comparison["dimension"] != "age_range")
            & (comparison["higher_observed_rate"]
                != global_winner)
            & (comparison["higher_observed_rate"]
                != "Equal")
        ].copy()

    other_reversals["label"] = (
        other_reversals["dimension"]
        .str.replace("_", " ")
        .str.capitalize()
        + ": "
        + other_reversals["segment"].astype(str)
    )

    plot_data = pd.concat(
        [age_comparison, other_reversals],
        ignore_index=True
    )


    # Add aggregate campaign performance

    overall_row = pd.DataFrame({
        "label": ["Overall performance"],
        "rate_x": [overall_rates["X"]],
        "rate_y": [overall_rates["Y"]]
    })

    plot_data = pd.concat(
        [overall_row, plot_data],
        ignore_index=True
    )

    positions = np.arange(
        len(plot_data)
    )

    fig, ax = plt.subplots(figsize=(13, 8))

    for position, (_, row) in zip(
        positions,
        plot_data.iterrows()
    ):

        if row["label"] == "Overall performance":

            line_color = "black"

        elif row["rate_y"] > row["rate_x"]:

            line_color = POSITIVE_COLOR

        else:

            line_color = NEUTRAL_COLOR

        ax.plot(
            [
                row["rate_x"],
                row["rate_y"]
            ],
            [
                position,
                position
            ],
            color=line_color,
            linewidth=2.5,
            zorder=1
        )

    ax.scatter(
        plot_data["rate_x"],
        positions,
        color=PRIMARY_COLOR,
        s=95,
        label="Campaign Type X",
        zorder=3
    )

    ax.scatter(
        plot_data["rate_y"],
        positions,
        color=SECONDARY_COLOR,
        s=95,
        label="Campaign Type Y",
        zorder=3
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        plot_data["label"]
    )

    ax.invert_yaxis()

    ax.set_title(
        "The Conversion Paradox: "
        "Aggregate vs Segment Performance"
    )

    ax.set_xlabel("Observed Redemption Rate (%)")

    ax.set_xlim(
        0,
        max(
            plot_data["rate_x"].max(),
            plot_data["rate_y"].max()
        ) * 1.20
    )

    ax.legend(loc="lower right")

    fig.text(
        0.5,
        0.015,
        "Descriptive comparisons only. "
        "Differences do not establish causal effects.",
        ha="center",
        fontsize=9
    )

    sns.despine(ax=ax)

    fig.tight_layout(
        rect=[0, 0.04, 1, 1]
    )

    return fig


# 10. PRE-CAMPAIGN FEATURE ANALYSIS
def analyse_pre_campaign_features(datasets):

    print("\n--- PRE-CAMPAIGN FEATURE ANALYSIS ---")

    features = datasets[
        "Pre-Campaign Behaviour"
    ].copy()

    numerical_columns = [
        "historical_transaction_records",
        "historical_shopping_days",
        "historical_spending",
        "historical_average_record_value",
        "historical_unique_products",
        "historical_unique_categories",
        "historical_coupon_discount",
        "historical_discounted_records",
        "recency_days"
    ]

    print(
        features[numerical_columns]
        .describe()
        .T
        .round(2)
        .to_string()
    )


    # 10.1. Calculate historical coupon engagement
    features["coupon_engagement"] = (
        features["historical_discounted_records"]
        / features["historical_transaction_records"]
        .replace(0, np.nan)
    )

    features["coupon_engagement"] = (
        features["coupon_engagement"].fillna(0)
    )


    # 10.2. Calculate observed history duration
    features["history_duration_days"] = (
        pd.to_datetime(features["start_date"])
        - pd.to_datetime(
            features["first_historical_purchase"]
        )
    ).dt.days


    # 10.3. Calculate normalized spending
    features["daily_historical_spending"] = (
        features["historical_spending"]
        / features["history_duration_days"]
        .replace(0, np.nan)
    )


    # 10.4. Verify temporal consistency
    campaign_dates = pd.to_datetime(
        features["start_date"]
    )

    last_purchase_dates = pd.to_datetime(
        features["last_historical_purchase"]
    )

    temporal_violations = (
        last_purchase_dates >= campaign_dates
    ).sum()

    duplicate_pairs = features.duplicated(
        subset=[
            "customer_id",
            "campaign_id"
        ]
    ).sum()

    print(
        f"\nCustomer-campaign pairs: "
        f"{len(features):,}"
    )

    print(
        f"Duplicate pairs: "
        f"{duplicate_pairs:,}"
    )

    print(
        f"Temporal violations: "
        f"{temporal_violations:,}"
    )

    if duplicate_pairs > 0:

        raise ValueError(
            "Duplicate customer-campaign pairs detected."
        )

    if temporal_violations > 0:

        raise ValueError(
            "Temporal data leakage detected."
        )

    print("\nAdditional exploratory features:")

    print(
        features[
            [
                "coupon_engagement",
                "history_duration_days",
                "daily_historical_spending"
            ]
        ]
        .describe()
        .T
        .round(3)
        .to_string()
    )

    print("\nPre-campaign feature verification: OK")

    return features


# 11. VISUALIZATION EXECUTION
def generate_visualizations(datasets):

    print("\nVISUALIZATION GENERATION")

    visualization_functions = {

        "01 - Coupon Redemption Distribution":
            plot_redemption_distribution,

        "02 - Individual Campaign Performance":
            plot_campaign_performance,

        "03 - Campaign Type Performance":
            plot_campaign_type_performance,

        "04 - Customer Spending Distribution":
            plot_customer_spending_distribution,

        "05 - Customer Purchasing Behaviour":
            plot_customer_purchasing_behaviour,

        "06 - Demographic Redemption Patterns":
            plot_demographic_heatmap,

        "07 - Coupon Performance and Reliability":
            plot_coupon_performance,

        "08 - Customer Product Preferences":
            plot_customer_preferences,

        "09 - Monthly Purchasing Trends":
            plot_monthly_trends,

        "10 - The Conversion Paradox":
            plot_conversion_paradox
    }

    figures = {}

    for chart_name, chart_function in (
        visualization_functions.items()
    ):

        figure = chart_function(
            datasets
        )

        figures[chart_name] = figure

        print(
            f"{chart_name}: Generated successfully."
        )

    print(
        f"\nTotal visualizations generated: "
        f"{len(figures)}"
    )

    return figures


# 12. MAIN EXECUTION
def main():

    print(
        "\nEXPLORATORY DATA ANALYSIS STARTED"
    )


    # 12.1. Configure visualizations
    configure_visualizations()


    # 12.2. Connect to the relational database
    connection = connect_database()

    try:

        # 12.3. Load analytical datasets
        datasets = load_analysis_data(
            connection
        )

    finally:

        connection.close()


    # 12.4. Perform descriptive statistics
    analyse_overall_performance(
        datasets
    )

    analyse_customer_statistics(
        datasets
    )

    analyse_campaign_statistics(
        datasets
    )

    analyse_coupon_statistics(
        datasets
    )


    # 12.5. Analyse feature relationships
    analyse_feature_relationships(
        datasets
    )


    # 12.6. Investigate the Conversion Paradox
    analyse_conversion_paradox(
        datasets
    )


    # 12.7. Analyse pre-campaign features
    analyse_pre_campaign_features(
        datasets
    )


    # 12.8. Generate analytical visualizations
    figures = generate_visualizations(
        datasets
    )

    print(
        "\nEXPLORATORY DATA ANALYSIS COMPLETED"
    )


    # 12.9. Display visualizations
    plt.show()

    return datasets, figures


if __name__ == "__main__":
    main()
