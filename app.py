# 1. IMPORTS
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from database import connect_database
from exploring import load_analysis_data, prepare_segment_comparison
from modeling import main as run_modelling, generate_recommendations
from evaluation import (
    prepare_evaluation_data,
    evaluate_predictive_performance,
    evaluate_calibration,
    evaluate_strategies,
    evaluate_selection_budgets,
    evaluate_campaign_performance,
    evaluate_segments,
    evaluate_cold_start,
    evaluate_feature_importance
)


# 2. CONFIGURATION
st.set_page_config(
    page_title="Marketing Decision Support",
    layout="wide"
)

sns.set_theme(style="whitegrid")

BLUE = "#315C83"
ORANGE = "#D49A52"

CAMPAIGN_COLORS = {
    "X": BLUE,
    "Y": ORANGE
}


# 3. DATA LOADING
@st.cache_data(show_spinner=False)
def load_business_data(database_version):
    connection = connect_database()

    try:
        return load_analysis_data(connection)
    finally:
        connection.close()


@st.cache_resource(show_spinner=False)
def load_modelling_results(database_version):
    return run_modelling()


@st.cache_data(show_spinner=False)
def load_evaluation_data(database_version):
    results = load_modelling_results(database_version)
    return prepare_evaluation_data(results)


@st.cache_data(show_spinner=False)
def load_predictive_analysis(database_version):
    results = load_modelling_results(database_version)
    predictions = load_evaluation_data(database_version)

    return {
        "Predictive Metrics": evaluate_predictive_performance(predictions),
        "Calibration": evaluate_calibration(predictions, results),
        "Campaign Performance": evaluate_campaign_performance(predictions),
        "Customer Segments": evaluate_segments(predictions),
        "Cold Start": evaluate_cold_start(predictions),
        "Feature Importance": evaluate_feature_importance(predictions, results)
    }


@st.cache_data(show_spinner=False)
def load_strategy_results(database_version, selection_rate):
    predictions = load_evaluation_data(database_version)
    return evaluate_strategies(predictions, selection_rate)


@st.cache_data(show_spinner=False)
def load_budget_results(database_version):
    predictions = load_evaluation_data(database_version)
    return evaluate_selection_budgets(predictions)


# 4. DISPLAY FUNCTIONS
def display_metrics(metrics):
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value)


def display_figure(figure):
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def display_table(data):
    st.dataframe(data, width="stretch", hide_index=True)


def display_result(result):
    if isinstance(result, pd.DataFrame):
        display_table(result)

    elif isinstance(result, pd.Series):
        display_table(result.rename("Value").reset_index())

    elif isinstance(result, dict):
        for key, value in result.items():
            st.markdown(f"**{str(key).replace('_', ' ').title()}**")
            display_result(value)

    elif isinstance(result, (tuple, list)):
        for value in result:
            display_result(value)

    else:
        st.write(result)


def download_dataframe(data, filename, label="Download CSV"):
    st.download_button(
        label,
        data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def create_bar_chart(
    data, x, y, title, xlabel, ylabel, horizontal=False
):
    figure, axis = plt.subplots(figsize=(10, 4))

    sns.barplot(
        data=data,
        x=x,
        y=y,
        color=BLUE,
        ax=axis
    )

    axis.set(
        title=title,
        xlabel=xlabel,
        ylabel=ylabel
    )

    if not horizontal:
        axis.tick_params(axis="x", rotation=45)

    display_figure(figure)


# 5. OVERVIEW
def display_overview(datasets):
    st.title("Marketing Decision Support")

    overall = datasets["Overall Performance"].iloc[0]
    campaigns = datasets["Campaign Performance"]
    customers = datasets["Customer Behaviour"]

    display_metrics([
        ("Historical Offers", f"{int(overall['total_offers']):,}"),
        ("Redemptions", f"{int(overall['redeemed_offers']):,}"),
        ("Redemption Rate", f"{overall['redemption_rate']:.2f}%"),
        ("Campaigns", f"{len(campaigns):,}")
    ])

    display_metrics([
        ("Customers", f"{len(customers):,}"),
        ("Transaction Records", f"{customers['transaction_records'].sum():,.0f}"),
        ("Recorded Spending", f"{customers['total_spending'].sum():,.0f}")
    ])

    left, right = st.columns(2)

    with left:
        create_bar_chart(
            datasets["Campaign Type Performance"],
            "campaign_type",
            "redemption_rate",
            "Redemption Rate by Campaign Type",
            "Campaign Type",
            "Redemption Rate (%)"
        )

    with right:
        monthly = datasets["Monthly Trends"]

        figure, axis = plt.subplots(figsize=(10, 4))

        axis.plot(
            monthly["month"],
            monthly["total_spending"],
            color=BLUE
        )

        axis.set(
            title="Monthly Spending",
            xlabel="Month",
            ylabel="Recorded Spending"
        )

        axis.tick_params(axis="x", rotation=45)

        display_figure(figure)

    st.caption(
        "Spending uses unspecified dataset monetary units. "
        "Monthly changes may reflect differences in data coverage."
    )


# 6. CAMPAIGNS
def display_campaigns(datasets):
    st.title("Campaign Performance")

    campaigns = datasets["Campaign Performance"]
    types = sorted(campaigns["campaign_type"].unique())

    left, right = st.columns(2)

    with left:
        selected_types = st.multiselect(
            "Campaign Type",
            types,
            default=types
        )

    with right:
        minimum_offers = st.number_input(
            "Minimum Offers",
            min_value=0,
            value=0,
            step=100
        )

    filtered = campaigns[
        campaigns["campaign_type"].isin(selected_types)
        & (campaigns["total_offers"] >= minimum_offers)
    ].copy()

    if filtered.empty:
        st.warning("No campaigns match the filters.")
        return

    offers = filtered["total_offers"].sum()
    redeemed = filtered["redeemed_offers"].sum()

    rate = redeemed / offers * 100 if offers else 0

    display_metrics([
        ("Campaigns", len(filtered)),
        ("Offers", f"{offers:,}"),
        ("Redemptions", f"{redeemed:,}"),
        ("Redemption Rate", f"{rate:.2f}%")
    ])

    filtered = filtered.sort_values(
        "redemption_rate",
        ascending=False
    )

    chart_data = filtered.assign(
        campaign_id=filtered["campaign_id"].astype(str)
    )

    figure, axis = plt.subplots(figsize=(10, 4))

    sns.barplot(
        data=chart_data,
        x="campaign_id",
        y="redemption_rate",
        hue="campaign_type",
        palette=CAMPAIGN_COLORS,
        dodge=False,
        ax=axis
    )

    axis.set(
        xlabel="Campaign",
        ylabel="Redemption Rate (%)"
    )

    display_figure(figure)
    display_table(filtered)

    download_dataframe(
        filtered,
        "campaign_performance.csv"
    )

    st.subheader("The Conversion Paradox")

    comparison = prepare_segment_comparison(datasets)

    if isinstance(comparison, tuple):
        comparison = comparison[0]

    left, right = st.columns(2)

    with left:
        dimension = st.selectbox(
            "Customer Segment",
            sorted(comparison["dimension"].unique())
        )

    with right:
        minimum = st.slider(
            "Minimum Offers per Type",
            0, 1000, 100, 50
        )

    selected = comparison[
        (comparison["dimension"] == dimension)
        & (comparison["offers_x"] >= minimum)
        & (comparison["offers_y"] >= minimum)
    ]

    if selected.empty:
        st.warning("Insufficient observations for this segment.")
        return

    plot_data = selected.melt(
        id_vars="segment",
        value_vars=["rate_x", "rate_y"],
        var_name="campaign_type",
        value_name="redemption_rate"
    )

    plot_data["campaign_type"] = plot_data["campaign_type"].map({
        "rate_x": "X",
        "rate_y": "Y"
    })

    figure, axis = plt.subplots(figsize=(10, 4))

    sns.barplot(
        data=plot_data,
        x="segment",
        y="redemption_rate",
        hue="campaign_type",
        palette=CAMPAIGN_COLORS,
        ax=axis
    )

    axis.set(
        xlabel="Customer Segment",
        ylabel="Redemption Rate (%)"
    )

    axis.tick_params(axis="x", rotation=45)

    display_figure(figure)
    display_table(selected)

    st.caption(
        "Segment comparisons use all historical campaigns, independently "
        "of the campaign filters above. Observed differences do not prove causal effects."
    )


# 7. CUSTOMERS
def display_customers(datasets):
    st.title("Customer Behaviour")

    customers = datasets["Customer Behaviour"]
    preferences = datasets["Customer Preferences"]

    display_metrics([
        ("Customers", f"{len(customers):,}"),
        ("Median Spending", f"{customers['total_spending'].median():,.2f}"),
        ("Average Shopping Days", f"{customers['shopping_days'].mean():.1f}"),
        ("Average Unique Products", f"{customers['unique_products'].mean():.1f}")
    ])

    left, right = st.columns(2)

    with left:
        figure, axis = plt.subplots(figsize=(9, 4))

        sns.histplot(
            data=customers,
            x="total_spending",
            bins=40,
            color=BLUE,
            ax=axis
        )

        axis.set(
            title="Spending Distribution",
            xlabel="Recorded Spending"
        )

        display_figure(figure)

    with right:
        figure, axis = plt.subplots(figsize=(9, 4))

        sns.scatterplot(
            data=customers,
            x="shopping_days",
            y="total_spending",
            color=BLUE,
            alpha=0.6,
            ax=axis
        )

        axis.set(
            title="Purchasing Behaviour",
            xlabel="Shopping Days",
            ylabel="Recorded Spending"
        )

        display_figure(figure)

    st.subheader("Customer Profile")

    customer_id = st.selectbox(
        "Customer ID",
        sorted(customers["customer_id"].unique())
    )

    customer = customers[
        customers["customer_id"] == customer_id
    ].iloc[0]

    display_metrics([
        ("Spending", f"{customer['total_spending']:,.2f}"),
        ("Shopping Days", f"{customer['shopping_days']:,}"),
        ("Unique Products", f"{customer['unique_products']:,}"),
        ("Coupon Discounts", f"{customer['total_coupon_discount']:,.2f}")
    ])

    customer_preferences = preferences[
        preferences["customer_id"] == customer_id
    ].sort_values(
        "category_spending",
        ascending=False
    )

    if not customer_preferences.empty:
        create_bar_chart(
            customer_preferences.head(10),
            "category_spending",
            "category",
            "Top Product Categories",
            "Recorded Spending",
            "Category",
            horizontal=True
        )

        display_table(customer_preferences)

    st.subheader("Demographic Performance")

    demographic_data = datasets["Demographic Performance"]

    left, right = st.columns(2)

    with left:
        dimension = st.selectbox(
            "Demographic Dimension",
            list(demographic_data)
        )

    with right:
        minimum = st.number_input(
            "Minimum Segment Offers",
            min_value=0,
            value=100,
            step=50
        )

    segments = demographic_data[dimension]

    segments = segments[
        segments["total_offers"] >= minimum
    ]

    if segments.empty:
        st.warning("No segments match the filter.")

    else:
        create_bar_chart(
            segments,
            "segment",
            "redemption_rate",
            "Redemption by Customer Segment",
            "Segment",
            "Redemption Rate (%)"
        )

        display_table(segments)

    st.caption(
        "Demographic data is incomplete and excluded from model training."
    )


# 8. MODEL EVALUATION
def display_model(database_version):
    st.title("Model Evaluation")

    with st.spinner("Loading model evaluation..."):
        results = load_modelling_results(database_version)
        analysis = load_predictive_analysis(database_version)

    training = results["Training Results"]

    st.metric(
        "Selected Model",
        training["Best Model Name"]
    )

    validation = training["Validation Results"]

    create_bar_chart(
        validation,
        "validation_average_precision",
        "model",
        "Validation Model Comparison",
        "Average Precision",
        "Model",
        horizontal=True
    )

    display_table(validation)

    st.caption(
        "Average Precision is used for model selection because redemptions are rare."
    )

    section = st.selectbox(
        "Internal Test Analysis",
        list(analysis)
    )

    display_result(analysis[section])

    if section == "Calibration":
        st.caption(
            "Estimated probabilities may differ from actual redemption rates."
        )

    elif section == "Customer Segments":
        st.caption(
            "Segment differences alone do not establish fairness or discrimination."
        )

    elif section == "Feature Importance":
        st.caption(
            "Predictive importance does not establish causality."
        )


# 9. RECOMMENDATIONS
def display_recommendations(database_version):
    st.title("Recommendations")

    with st.spinner("Loading recommendations..."):
        results = load_modelling_results(database_version)

    original = results["Recommendations"]
    model_name = results["Training Results"]["Best Model Name"]

    percentage = st.slider(
        "Selection Budget (%) per Campaign",
        1, 100, 10
    )

    recommendations = generate_recommendations(
        original.copy(),
        selection_rate=percentage / 100,
        actionable=model_name != "Dummy Classifier"
    )

    priority_values = [
        "Priority Offer",
        "Priority Offer - Review Evidence"
    ]

    prioritized = recommendations[
        recommendations["recommendation_priority"].isin(priority_values)
    ]

    average = prioritized["redemption_probability_pct"].mean()

    display_metrics([
        ("Available Offers", f"{len(recommendations):,}"),
        ("Prioritized Offers", f"{len(prioritized):,}"),
        ("Prioritized Customers", f"{prioritized['customer_id'].nunique():,}"),
        (
            "Average Priority Score",
            f"{average:.2f}%" if not prioritized.empty else "N/A"
        )
    ])

    left, middle, right = st.columns(3)

    with left:
        campaigns = sorted(
            recommendations["campaign_id"].unique()
        )

        selected_campaigns = st.multiselect(
            "Campaign",
            campaigns,
            default=campaigns
        )

    with middle:
        priorities = sorted(
            recommendations["recommendation_priority"].unique()
        )

        selected_priorities = st.multiselect(
            "Priority",
            priorities,
            default=[
                value for value in priorities
                if value in priority_values
            ]
        )

    with right:
        evidence = sorted(
            recommendations["historical_evidence"].unique()
        )

        selected_evidence = st.multiselect(
            "Historical Evidence",
            evidence,
            default=evidence
        )

    customer_id = st.text_input(
        "Customer ID (optional)"
    ).strip()

    filtered = recommendations[
        recommendations["campaign_id"].isin(selected_campaigns)
        & recommendations["recommendation_priority"].isin(selected_priorities)
        & recommendations["historical_evidence"].isin(selected_evidence)
    ]

    if customer_id:
        filtered = filtered[
            filtered["customer_id"].astype(str) == customer_id
        ]

    filtered = filtered.sort_values(
        "redemption_probability",
        ascending=False
    )

    st.write(f"Matching offers: {len(filtered):,}")

    if filtered.empty:
        st.warning("No recommendations match the filters.")
        return

    columns = [
        "customer_id",
        "campaign_id",
        "coupon_id",
        "redemption_probability_pct",
        "campaign_rank",
        "customer_offer_rank",
        "category_spending_share",
        "historical_evidence",
        "recommendation_priority",
        "recommendation_reason"
    ]

    available_columns = [
        column for column in columns
        if column in filtered.columns
    ]

    display_data = filtered[available_columns].copy()

    st.dataframe(
        display_data,
        width="stretch",
        hide_index=True,
        column_config={
            "customer_id": "Customer",
            "campaign_id": "Campaign",
            "coupon_id": "Coupon",

            "redemption_probability_pct": st.column_config.NumberColumn(
                "Predicted Redemption (%)",
                format="%.2f"
            ),

            "campaign_rank": "Campaign Rank",
            "customer_offer_rank": "Customer Offer Rank",
            "historical_evidence": "Historical Evidence",
            "recommendation_priority": "Priority",
            "recommendation_reason": "Supporting Context"
        }
    )

    download_dataframe(
        display_data,
        "marketing_recommendations.csv",
        "Download Recommendations"
    )

    distribution = (
        filtered["recommendation_priority"]
        .value_counts()
        .rename_axis("priority")
        .reset_index(name="total_offers")
    )

    create_bar_chart(
        distribution,
        "total_offers",
        "priority",
        "Filtered Offer Prioritization",
        "Offers",
        "Priority",
        horizontal=True
    )

    st.caption(
        "Budget means number of offers, not money. "
        "External outcomes are unknown. Evidence categories are heuristic; "
        "multiple offers may target the same customer."
    )


# 10. STRATEGY SIMULATOR
def display_simulator(database_version):
    st.title("Strategy Simulator")

    percentage = st.slider(
        "Selection Budget (%)",
        1, 100, 10
    )

    with st.spinner("Comparing strategies..."):
        results = load_strategy_results(
            database_version,
            percentage / 100
        )

    display_result(results)

    if st.checkbox("Compare All Budget Scenarios", value=False):
        with st.spinner("Loading budget scenarios..."):
            display_result(
                load_budget_results(database_version)
            )

    st.caption(
        "Historical simulation compares offer selection strategies, "
        "not causal conversion gains, financial savings or return on investment."
    )


# 11. METHODOLOGY
def display_methodology():
    st.title("Methodology & Limitations")

    st.markdown(
        "**Research Question:** Can historical purchasing behaviour "
        "and campaign performance help prioritize personalized marketing offers?"
    )

    st.markdown(
        "**Dataset:** [AmExpert 2019]"
        "(https://www.kaggle.com/datasets/bharath901/amexpert-2019)"
    )

    st.subheader("Methodology")

    st.markdown("""
    - Data cleaning, SQLite integration and exploratory analysis.
    - 29 predictive features available before campaign start.
    - Temporal training, validation and testing of four classifiers.
    - Selection using Average Precision and prioritization per campaign.
    """)

    st.subheader("Limitations")

    st.markdown("""
    - Observational data cannot establish causal marketing effects.
    - Less than 1% of labelled offers were redeemed.
    - Internal evaluation covers only three campaigns.
    - External outcomes are unknown.
    - Transaction data ends before external campaigns.
    - Predicted probabilities may differ from actual outcomes.
    - Demographic information is incomplete and its timing is unknown.
    - Campaign costs, margins, inventory and customer contact limits
      are unavailable.
    """)

    st.caption(
        "Recommendations require human review and prospective validation."
    )


# 12. MAIN
def main():
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Campaigns",
            "Customers",
            "Model Evaluation",
            "Recommendations",
            "Strategy Simulator",
            "Methodology & Limitations"
        ]
    )

    if page == "Methodology & Limitations":
        display_methodology()
        return

    database = Path("marketing.db")

    if not database.exists():
        st.error(
            "Database not found. Run python database.py first."
        )
        st.stop()

    database_version = database.stat().st_mtime_ns

    if page in ["Overview", "Campaigns", "Customers"]:

        with st.spinner("Loading business data..."):
            datasets = load_business_data(database_version)

        if page == "Overview":
            display_overview(datasets)

        elif page == "Campaigns":
            display_campaigns(datasets)

        else:
            display_customers(datasets)

    elif page == "Model Evaluation":
        display_model(database_version)

    elif page == "Recommendations":
        display_recommendations(database_version)

    elif page == "Strategy Simulator":
        display_simulator(database_version)


if __name__ == "__main__":
    main()