# 01. LIBRARY IMPORTS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_curve
)

from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from modeling import (
    main as run_modelling,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
    DEFAULT_SELECTION_RATE
)

# 02. EVALUATION CONFIGURATION
SELECTION_RATES = [
    0.01,
    0.05,
    0.10,
    0.15,
    0.20,
    0.30,
    0.50,
    1.00
]

RANDOM_REPETITIONS = 100

MINIMUM_SEGMENT_OFFERS = 100
MINIMUM_SEGMENT_REDEMPTIONS = 5
MINIMUM_SEGMENT_CUSTOMERS = 10

PRIMARY_COLOR = "#315C83"
POSITIVE_COLOR = "#39856B"
SECONDARY_COLOR = "#D49A52"
NEUTRAL_COLOR = "#A5ABB3"

PREDICTIVE_STRATEGY = "Predictive Recommendation"

STRATEGY_COLUMNS = {
    "Historical Customer Performance": "customer_prior_rate",
    "Historical Coupon Performance": "coupon_prior_rate",
    "Customer Affinity": "category_spending_share",
    PREDICTIVE_STRATEGY: "redemption_probability"
}

# 03. VISUALIZATION CONFIGURATION
def configure_visualizations():

    sns.set_theme(
        style="whitegrid",
        context="notebook"
    )

    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "figure.dpi": 120,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "axes.titleweight": "bold"
    })


# 04. EVALUATION DATA PREPARATION
def prepare_evaluation_data(modelling_results):

    print("\nEVALUATION DATA PREPARATION")

    predictions = modelling_results[
        "Internal Predictions"
    ].copy()

    required_columns = list(set(
        list(FEATURE_COLUMNS)
        + list(STRATEGY_COLUMNS.values())
        + [
            TARGET_COLUMN,
            "id",
            "customer_id",
            "campaign_id",
            "coupon_id",
            "start_date",
            "end_date"
        ]
    ))

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing evaluation columns: {missing_columns}"
        )

    if predictions[TARGET_COLUMN].isna().any():

        raise ValueError(
            "Missing observed outcomes."
        )

    if predictions["id"].duplicated().any():

        raise ValueError(
            "Duplicate evaluation offers."
        )

    if not predictions[
        "redemption_probability"
    ].between(0, 1).all():

        raise ValueError(
            "Invalid predicted probabilities."
        )

    if not predictions[TARGET_COLUMN].isin([0, 1]).all():

        raise ValueError(
            "Invalid target values."
        )

    predictions[TARGET_COLUMN] = (
        predictions[TARGET_COLUMN].astype(int)
    )

    predictions["start_date"] = pd.to_datetime(
        predictions["start_date"]
    )

    predictions["end_date"] = pd.to_datetime(
        predictions["end_date"]
    )

    if predictions[TARGET_COLUMN].nunique() != 2:

        raise ValueError(
            "Evaluation requires both outcome classes."
        )

    for score_column in STRATEGY_COLUMNS.values():

        if not np.isfinite(
            predictions[score_column].astype(float)
        ).all():

            raise ValueError(
                f"Invalid strategy scores: {score_column}"
            )

    predictions = predictions.sort_values(
        "id"
    ).reset_index(drop=True)

    print(f"Evaluation offers: {len(predictions):,}")

    print(
        f"Observed redemptions: "
        f"{predictions[TARGET_COLUMN].sum():,}"
    )

    print(
        f"Observed redemption rate: "
        f"{predictions[TARGET_COLUMN].mean() * 100:.4f}%"
    )

    print(
        f"Evaluation campaigns: "
        f"{predictions['campaign_id'].nunique()}"
    )

    print("Evaluation data validation: OK")

    return predictions

# 05. PREDICTIVE PERFORMANCE EVALUATION
def evaluate_predictive_performance(predictions):

    print("\nPREDICTIVE PERFORMANCE")

    y_true = predictions[TARGET_COLUMN]

    probabilities = predictions[
        "redemption_probability"
    ]

    baseline = y_true.mean()

    average_precision = average_precision_score(
        y_true,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

    brier = brier_score_loss(
        y_true,
        probabilities
    )

    cross_entropy = log_loss(
        y_true,
        probabilities,
        labels=[0, 1]
    )

    results = pd.DataFrame({

        "metric": [
            "Observed Redemption Rate",
            "Average Precision",
            "Average Precision Baseline",
            "AP Relative to Baseline",
            "ROC AUC",
            "Brier Score",
            "Log Loss",
            "Mean Predicted Probability"
        ],

        "value": [
            baseline,
            average_precision,
            baseline,
            average_precision / baseline,
            roc_auc,
            brier,
            cross_entropy,
            probabilities.mean()
        ]

    })

    print(
        results.round(6).to_string(index=False)
    )

    return results

# 06. PROBABILITY CALIBRATION
def evaluate_calibration(
    predictions,
    modelling_results
):

    print("\nPROBABILITY CALIBRATION")

    y_true = predictions[TARGET_COLUMN]

    probabilities = predictions[
        "redemption_probability"
    ]

    labelled = modelling_results[
        "Partitions"
    ]["All Labelled"].copy()

    labelled["end_date"] = pd.to_datetime(
        labelled["end_date"]
    )

    cutoff = predictions["start_date"].min()

    historical_data = labelled[
        labelled["end_date"] < cutoff
    ]

    if historical_data.empty:

        raise ValueError(
            "No historical outcomes available for calibration baseline."
        )

    historical_prior = historical_data[
        TARGET_COLUMN
    ].mean()

    baseline_probabilities = np.full(
        len(predictions),
        historical_prior
    )

    model_brier = brier_score_loss(
        y_true,
        probabilities
    )

    baseline_brier = brier_score_loss(
        y_true,
        baseline_probabilities
    )

    calibration_summary = pd.DataFrame({

        "metric": [
            "Historical Baseline Probability",
            "Observed Redemption Rate",
            "Mean Predicted Probability",
            "Observed Redemptions",
            "Expected Redemptions",
            "Model Brier Score",
            "Baseline Brier Score",
            "Brier Skill Score",
            "Model Log Loss",
            "Baseline Log Loss"
        ],

        "value": [
            historical_prior,
            y_true.mean(),
            probabilities.mean(),
            y_true.sum(),
            probabilities.sum(),
            model_brier,
            baseline_brier,
            (
                1 - model_brier / baseline_brier
                if baseline_brier > 0
                else np.nan
            ),
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1]
            ),
            log_loss(
                y_true,
                baseline_probabilities,
                labels=[0, 1]
            )
        ]

    })

    print(
        calibration_summary.round(6)
        .to_string(index=False)
    )

    calibration_data = predictions[
        [
            TARGET_COLUMN,
            "redemption_probability"
        ]
    ].copy()

    if probabilities.nunique() > 1:

        calibration_data["probability_group"] = pd.qcut(
            probabilities,
            q=10,
            duplicates="drop"
        )

    else:

        calibration_data["probability_group"] = (
            "All Predictions"
        )

    calibration_groups = (

        calibration_data.groupby(
            "probability_group",
            observed=True
        )

        .agg(
            total_offers=(
                TARGET_COLUMN,
                "count"
            ),
            observed_redemptions=(
                TARGET_COLUMN,
                "sum"
            ),
            observed_rate=(
                TARGET_COLUMN,
                "mean"
            ),
            mean_predicted_probability=(
                "redemption_probability",
                "mean"
            )
        )

        .reset_index()

    )

    calibration_groups["calibration_gap"] = (

        calibration_groups[
            "mean_predicted_probability"
        ]

        - calibration_groups["observed_rate"]

    )

    print("\nCalibration groups:")

    print(
        calibration_groups.round(6)
        .to_string(index=False)
    )

    return calibration_summary, calibration_groups

# 07. COMMERCIAL STRATEGY SELECTION
# 7.1. Select offers within each campaign
def select_strategy_offers(
    predictions,
    score_column,
    selection_rate,
    random_state=RANDOM_STATE
):

    if not 0 < selection_rate <= 1:

        raise ValueError(
            "Invalid selection rate."
        )

    data = predictions.copy()

    rng = np.random.default_rng(
        random_state
    )

    # Random tie-breaking avoids favouring
    # arbitrary offer identifiers.

    data["_tie_breaker"] = rng.random(
        len(data)
    )

    if score_column is None:

        data["_strategy_score"] = rng.random(
            len(data)
        )

    else:

        data["_strategy_score"] = data[
            score_column
        ]

    data = data.sort_values(

        [
            "campaign_id",
            "_strategy_score",
            "_tie_breaker"
        ],

        ascending=[
            True,
            False,
            True
        ]

    )

    data["_campaign_rank"] = (

        data.groupby("campaign_id")

        .cumcount() + 1

    )

    campaign_sizes = (

        data.groupby("campaign_id")

        ["id"]

        .transform("count")

    )

    data["_selection_budget"] = (

        np.ceil(
            campaign_sizes * selection_rate
        )

        .astype(int)

    )

    selected = data[

        data["_campaign_rank"]
        <= data["_selection_budget"]

    ].copy()

    return selected


# 7.2. Calculate commercial evaluation metrics
def calculate_strategy_metrics(
    selected,
    predictions,
    strategy_name,
    selection_rate
):

    total_offers = len(predictions)

    total_redemptions = predictions[
        TARGET_COLUMN
    ].sum()

    selected_offers = len(selected)

    captured_redemptions = selected[
        TARGET_COLUMN
    ].sum()

    baseline_rate = (
        total_redemptions / total_offers
    )

    precision = (
        captured_redemptions / selected_offers
    )

    recall = (
        captured_redemptions / total_redemptions
        if total_redemptions > 0
        else np.nan
    )

    lift = (
        precision / baseline_rate
        if baseline_rate > 0
        else np.nan
    )

    return {

        "strategy": strategy_name,

        "selection_rate": selection_rate,

        "actual_selection_rate":
            selected_offers / total_offers,

        "selected_offers": selected_offers,

        "captured_redemptions":
            captured_redemptions,

        "precision": precision,

        "recall": recall,

        "lift": lift,

        "selected_customers":
            selected["customer_id"].nunique()

    }

# 08. RANDOM SELECTION BASELINE
def evaluate_random_strategy(
    predictions,
    selection_rate
):

    repetitions = []

    for repetition in range(
        RANDOM_REPETITIONS
    ):

        selected = select_strategy_offers(

            predictions,

            score_column=None,

            selection_rate=selection_rate,

            random_state=RANDOM_STATE + repetition

        )

        metrics = calculate_strategy_metrics(

            selected,

            predictions,

            "Random Selection",

            selection_rate

        )

        repetitions.append(metrics)

    results = pd.DataFrame(repetitions)

    summary = {

        "strategy": "Random Selection",

        "selection_rate": selection_rate,

        "actual_selection_rate":
            results["actual_selection_rate"].mean(),

        "selected_offers":
            int(results["selected_offers"].iloc[0]),

        "captured_redemptions":
            results["captured_redemptions"].mean(),

        "precision":
            results["precision"].mean(),

        "recall":
            results["recall"].mean(),

        "lift":
            results["lift"].mean(),

        "selected_customers":
            results["selected_customers"].mean(),

        "random_redemptions_std":
            results["captured_redemptions"].std(),

        "random_redemptions_p025":
            results["captured_redemptions"].quantile(0.025),

        "random_redemptions_p975":
            results["captured_redemptions"].quantile(0.975)

    }

    return summary

# 09. COMMERCIAL STRATEGY COMPARISON
def evaluate_strategies(
    predictions,
    selection_rate=DEFAULT_SELECTION_RATE
):

    print(
        f"\nSTRATEGY COMPARISON: "
        f"{selection_rate * 100:.0f}% BUDGET "
    )

    results = []

    random_result = evaluate_random_strategy(
        predictions,
        selection_rate
    )

    results.append(random_result)

    for strategy_name, score_column in (
        STRATEGY_COLUMNS.items()
    ):

        selected = select_strategy_offers(
            predictions,
            score_column,
            selection_rate
        )

        metrics = calculate_strategy_metrics(
            selected,
            predictions,
            strategy_name,
            selection_rate
        )

        results.append(metrics)

    comparison = pd.DataFrame(results)

    if comparison["selected_offers"].nunique() != 1:

        raise ValueError(
            "Strategies have unequal selection budgets."
        )

    random_redemptions = random_result[
        "captured_redemptions"
    ]

    comparison["additional_captured_redemptions"] = (

        comparison["captured_redemptions"]

        - random_redemptions

    )

    comparison["relative_to_random"] = (

        comparison["captured_redemptions"]

        / random_redemptions

        if random_redemptions > 0

        else np.nan

    )

    comparison = comparison.sort_values(

        "captured_redemptions",

        ascending=False

    ).reset_index(drop=True)

    display_columns = [

        "strategy",
        "selected_offers",
        "captured_redemptions",
        "precision",
        "recall",
        "lift",
        "additional_captured_redemptions",
        "relative_to_random"

    ]

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        f"\nRandom selection simulation range "
        f"(2.5%-97.5%): "
        f"{random_result['random_redemptions_p025']:.1f}"
        f" to "
        f"{random_result['random_redemptions_p975']:.1f}"
    )

    return comparison

# 10. SELECTION BUDGET ANALYSIS
def evaluate_selection_budgets(predictions):

    print("\nSELECTION BUDGET ANALYSIS")

    budget_results = []

    for selection_rate in SELECTION_RATES:

        comparison = evaluate_strategies(
            predictions,
            selection_rate
        )

        budget_results.append(comparison)

    results = pd.concat(
        budget_results,
        ignore_index=True
    )

    print(
        f"\nBudget scenarios evaluated: "
        f"{len(SELECTION_RATES)}"
    )

    print(
        f"Strategy-budget combinations: "
        f"{len(results)}"
    )

    return results

# 11. CAMPAIGN-LEVEL EVALUATION

def evaluate_campaign_performance(predictions):

    print("\n CAMPAIGN-LEVEL EVALUATION")

    results = []

    for campaign_id, group in (

        predictions.groupby("campaign_id")

    ):

        y_true = group[TARGET_COLUMN]

        probabilities = group[
            "redemption_probability"
        ]

        observed_rate = y_true.mean()

        if y_true.nunique() == 2:

            ap = average_precision_score(
                y_true,
                probabilities
            )

            auc = roc_auc_score(
                y_true,
                probabilities
            )

        else:

            ap = np.nan

            auc = np.nan

        selected = select_strategy_offers(

            group,

            "redemption_probability",

            DEFAULT_SELECTION_RATE

        )

        strategy_metrics = calculate_strategy_metrics(

            selected,

            group,

            PREDICTIVE_STRATEGY,

            DEFAULT_SELECTION_RATE

        )

        results.append({

            "campaign_id": campaign_id,

            "campaign_type":
                group["campaign_type"].iloc[0],

            "total_offers": len(group),

            "unique_customers":
                group["customer_id"].nunique(),

            "observed_redemptions": y_true.sum(),

            "observed_rate": observed_rate,

            "mean_predicted_probability":
                probabilities.mean(),

            "average_precision": ap,

            "roc_auc": auc,

            "brier_score": brier_score_loss(
                y_true,
                probabilities
            ),

            "selected_offers":
                strategy_metrics["selected_offers"],

            "captured_redemptions":
                strategy_metrics["captured_redemptions"],

            "selection_precision":
                strategy_metrics["precision"],

            "selection_recall":
                strategy_metrics["recall"],

            "selection_lift":
                strategy_metrics["lift"]

        })

    campaign_results = pd.DataFrame(results)

    print(
        campaign_results.round(6)
        .to_string(index=False)
    )

    return campaign_results

# 12. CUSTOMER SEGMENT EVALUATION
def evaluate_segments(predictions):

    print("\nCUSTOMER SEGMENT EVALUATION")

    segment_columns = [

        "age_range",
        "income_bracket",
        "family_size",
        "marital_status",
        "rented",
        "no_of_children"

    ]

    # Retrieve demographic information from SQLite
    # if it is not included in the prediction dataset.

    missing_segments = [

        column

        for column in segment_columns

        if column not in predictions.columns

    ]

    data = predictions.copy()

    if missing_segments:

        from database import connect_database

        connection = connect_database()

        try:

            demographics = pd.read_sql_query(

                """
                SELECT *
                FROM customer_demographics
                """,

                connection

            )

        finally:

            connection.close()

        data = data.merge(

            demographics[
                ["customer_id"] + missing_segments
            ],

            on="customer_id",

            how="left",

            validate="many_to_one"

        )

    # Identify offers selected by the predictive strategy.

    selected = select_strategy_offers(

        predictions,

        "redemption_probability",

        DEFAULT_SELECTION_RATE

    )

    data["_selected"] = data["id"].isin(
        selected["id"]
    )

    results = []

    for segment_column in segment_columns:

        data[segment_column] = (

            data[segment_column]

            .astype("string")

            .fillna("Unavailable")

        )

        for segment, group in (

            data.groupby(segment_column)

        ):

            y_true = group[TARGET_COLUMN]

            probabilities = group[
                "redemption_probability"
            ]

            unique_customers = group[
                "customer_id"
            ].nunique()

            sufficient_evidence = (

                len(group) >= MINIMUM_SEGMENT_OFFERS

                and unique_customers
                >= MINIMUM_SEGMENT_CUSTOMERS

                and y_true.sum()
                >= MINIMUM_SEGMENT_REDEMPTIONS

                and y_true.nunique() == 2

            )

            if sufficient_evidence:

                ap = average_precision_score(
                    y_true,
                    probabilities
                )

            else:

                ap = np.nan

            selected_group = group[
                group["_selected"]
            ]

            selected_offers = len(
                selected_group
            )

            captured_redemptions = selected_group[
                TARGET_COLUMN
            ].sum()

            results.append({

                "dimension": segment_column,

                "segment": segment,

                "total_offers": len(group),

                "unique_customers":
                    unique_customers,

                "observed_redemptions":
                    y_true.sum(),

                "observed_rate":
                    y_true.mean(),

                "mean_predicted_probability":
                    probabilities.mean(),

                "average_precision": ap,

                "selected_offers":
                    selected_offers,

                "segment_selection_rate":
                    selected_offers / len(group),

                "captured_redemptions":
                    captured_redemptions,

                "selection_precision":

                    captured_redemptions / selected_offers

                    if selected_offers > 0

                    else np.nan,

                "selection_recall":

                    captured_redemptions / y_true.sum()

                    if y_true.sum() > 0

                    else np.nan,

                "evidence_status":

                    "Minimum Support Met"

                    if sufficient_evidence

                    else "Limited Support"

            })

    segment_results = pd.DataFrame(results)

    print(
        segment_results.round(6)
        .to_string(index=False)
    )

    return segment_results

# 13. COLD-START PERFORMANCE
def evaluate_cold_start(predictions):

    print("\nCOLD-START EVALUATION")

    data = predictions.copy()

    data["coupon_history_status"] = np.where(

        data["coupon_prior_offers"] == 0,

        "No Historical Evidence",

        "Historical Evidence Available"

    )

    results = []

    for status, group in (

        data.groupby("coupon_history_status")

    ):

        y_true = group[TARGET_COLUMN]

        probabilities = group[
            "redemption_probability"
        ]

        if y_true.nunique() == 2:

            ap = average_precision_score(
                y_true,
                probabilities
            )

            auc = roc_auc_score(
                y_true,
                probabilities
            )

        else:

            ap = np.nan

            auc = np.nan

        baseline = y_true.mean()

        results.append({

            "history_status": status,

            "total_offers": len(group),

            "unique_coupons":
                group["coupon_id"].nunique(),

            "observed_redemptions":
                y_true.sum(),

            "observed_rate":
                baseline,

            "mean_predicted_probability":
                probabilities.mean(),

            "average_precision": ap,

            "ap_relative_to_baseline":

                ap / baseline

                if baseline > 0

                else np.nan,

            "roc_auc": auc,

            "brier_score": brier_score_loss(
                y_true,
                probabilities
            )

        })

    cold_start_results = pd.DataFrame(results)

    print(
        cold_start_results.round(6)
        .to_string(index=False)
    )

    return cold_start_results

# 14. FEATURE IMPORTANCE ANALYSIS
def evaluate_feature_importance(
    predictions,
    modelling_results
):

    print("\nFEATURE IMPORTANCE")

    model = modelling_results[
        "Internal Model"
    ]

    X = predictions[
        FEATURE_COLUMNS
    ]

    y = predictions[
        TARGET_COLUMN
    ]

    print(
        f"Evaluating {len(FEATURE_COLUMNS)} features."
    )

    print(
        "Permutation importance may take several minutes."
    )

    importance = permutation_importance(

        model,

        X,

        y,

        scoring="average_precision",

        n_repeats=5,

        random_state=RANDOM_STATE,

        n_jobs=1

    )

    results = pd.DataFrame({

        "feature": FEATURE_COLUMNS,

        "importance_mean":
            importance.importances_mean,

        "importance_std":
            importance.importances_std

    })

    results = results.sort_values(

        "importance_mean",

        ascending=False

    ).reset_index(drop=True)

    print(
        results.round(6)
        .to_string(index=False)
    )

    return results

# 15. EVALUATION VISUALIZATIONS
# 15.1. Precision-recall curve
def plot_precision_recall(predictions):

    y_true = predictions[TARGET_COLUMN]

    probabilities = predictions[
        "redemption_probability"
    ]

    precision, recall, _ = precision_recall_curve(
        y_true,
        probabilities
    )

    ap = average_precision_score(
        y_true,
        probabilities
    )

    fig, ax = plt.subplots()

    ax.plot(

        recall,

        precision,

        color=PRIMARY_COLOR,

        linewidth=2,

        label=f"Selected Model (AP = {ap:.4f})"

    )

    ax.axhline(

        y_true.mean(),

        color=NEUTRAL_COLOR,

        linestyle="--",

        label="No-skill baseline"

    )

    ax.set_title(
        "Precision-Recall Curve"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend()

    fig.tight_layout()

    return fig


# 15.2. ROC curve
def plot_roc_curve(predictions):

    y_true = predictions[TARGET_COLUMN]

    probabilities = predictions[
        "redemption_probability"
    ]

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    fig, ax = plt.subplots()

    ax.plot(

        fpr,

        tpr,

        color=PRIMARY_COLOR,

        linewidth=2,

        label=f"Selected Model (AUC = {auc:.4f})"

    )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color=NEUTRAL_COLOR,

        label="Random ranking"

    )

    ax.set_title(
        "Receiver Operating Characteristic Curve"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.legend()

    fig.tight_layout()

    return fig


# 15.3. Probability calibration curve
def plot_calibration(predictions):

    observed, predicted = calibration_curve(

        predictions[TARGET_COLUMN],

        predictions["redemption_probability"],

        n_bins=10,

        strategy="quantile"

    )

    fig, ax = plt.subplots()

    upper_limit = min(

        1,

        max(
            observed.max(),
            predicted.max(),
            0.01
        ) * 1.10

    )

    ax.plot(

        [0, upper_limit],

        [0, upper_limit],

        linestyle="--",

        color=NEUTRAL_COLOR,

        label="Perfect calibration"

    )

    ax.plot(

        predicted,

        observed,

        marker="o",

        color=PRIMARY_COLOR,

        linewidth=2,

        label="Selected Model"

    )

    ax.set_xlim(0, upper_limit)
    ax.set_ylim(0, upper_limit)

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.set_title(
        "Predicted vs Observed Redemption Probability"
    )

    ax.set_xlabel(
        "Mean Predicted Probability"
    )

    ax.set_ylabel(
        "Observed Redemption Rate"
    )

    ax.legend()

    fig.tight_layout()

    return fig


# 15.4. Commercial strategy comparison
def plot_strategy_comparison(comparison):

    data = comparison.sort_values(
        "captured_redemptions"
    )

    colors = [

        POSITIVE_COLOR

        if strategy == PREDICTIVE_STRATEGY

        else NEUTRAL_COLOR

        if strategy == "Random Selection"

        else PRIMARY_COLOR

        for strategy in data["strategy"]

    ]

    fig, ax = plt.subplots()

    bars = ax.barh(

        data["strategy"],

        data["captured_redemptions"],

        color=colors

    )

    labels = [

        f"{value:.1f}"

        if strategy == "Random Selection"

        else f"{value:.0f}"

        for strategy, value in zip(

            data["strategy"],

            data["captured_redemptions"]

        )

    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=4
    )

    ax.set_xlim(

        0,

        max(
            1,
            data["captured_redemptions"].max() * 1.20
        )

    )

    selection_rate = data[
        "selection_rate"
    ].iloc[0]

    ax.set_title(

        f"Observed Redemptions Captured by Strategy "
        f"({selection_rate:.0%} Budget)"

    )

    ax.set_xlabel(
        "Captured Redemptions"
    )

    fig.tight_layout()

    return fig


# 15.5. Cumulative gains curve
def plot_cumulative_gains(budget_results):

    fig, ax = plt.subplots()

    for strategy, group in (

        budget_results.groupby("strategy")

    ):

        group = group.sort_values(
            "actual_selection_rate"
        )

        x = np.concatenate([

            [0],

            group["actual_selection_rate"].to_numpy()

        ])

        y = np.concatenate([

            [0],

            group["recall"].to_numpy()

        ])

        ax.plot(

            x * 100,

            y * 100,

            marker="o",

            label=strategy,

            linewidth=3

            if strategy == PREDICTIVE_STRATEGY

            else 1.5

        )

    ax.set_title(
        "Cumulative Redemption Gains"
    )

    ax.set_xlabel(
        "Percentage of Offers Selected"
    )

    ax.set_ylabel(
        "Percentage of Observed Redemptions Captured"
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)

    ax.legend()

    fig.tight_layout()

    return fig


# 15.6. Lift by selection budget
def plot_budget_lift(budget_results):

    fig, ax = plt.subplots()

    data = budget_results.copy()

    data["selection_percentage"] = (

        data["actual_selection_rate"] * 100

    )

    sns.lineplot(

        data=data,

        x="selection_percentage",

        y="lift",

        hue="strategy",

        marker="o",

        errorbar=None,

        ax=ax

    )

    ax.axhline(

        1,

        color=NEUTRAL_COLOR,

        linestyle="--"

    )

    ax.set_title(
        "Commercial Lift Across Selection Budgets"
    )

    ax.set_xlabel(
        "Percentage of Offers Selected"
    )

    ax.set_ylabel(
        "Lift Relative to Overall Redemption Rate"
    )

    fig.tight_layout()

    return fig


# 15.7. Campaign-level performance
def plot_campaign_performance(campaign_results):

    data = campaign_results.copy()

    data["campaign"] = (

        data["campaign_id"].astype(str)

    )

    data["observed_rate_pct"] = (

        data["observed_rate"] * 100

    )

    data["predicted_rate_pct"] = (

        data["mean_predicted_probability"] * 100

    )

    plot_data = data.melt(

        id_vars="campaign",

        value_vars=[

            "observed_rate_pct",

            "predicted_rate_pct"

        ],

        var_name="rate_type",

        value_name="redemption_rate"

    )

    plot_data["rate_type"] = (

        plot_data["rate_type"].replace({

            "observed_rate_pct":
                "Observed",

            "predicted_rate_pct":
                "Predicted"

        })

    )

    fig, ax = plt.subplots()

    sns.barplot(

        data=plot_data,

        x="campaign",

        y="redemption_rate",

        hue="rate_type",

        palette=[

            PRIMARY_COLOR,

            SECONDARY_COLOR

        ],

        errorbar=None,

        ax=ax

    )

    ax.set_title(
        "Observed and Predicted Rates by Campaign"
    )

    ax.set_xlabel("Campaign")
    ax.set_ylabel("Redemption Rate (%)")

    fig.tight_layout()

    return fig


# 15.8. Cold-start performance
def plot_cold_start(cold_start_results):

    data = cold_start_results.copy()

    data["observed_rate_pct"] = (

        data["observed_rate"] * 100

    )

    data["average_precision_pct"] = (

        data["average_precision"] * 100

    )

    plot_data = data.melt(

        id_vars="history_status",

        value_vars=[

            "observed_rate_pct",

            "average_precision_pct"

        ],

        var_name="metric",

        value_name="value"

    )

    plot_data["metric"] = (

        plot_data["metric"].replace({

            "observed_rate_pct":
                "AP Baseline",

            "average_precision_pct":
                "Average Precision"

        })

    )

    fig, ax = plt.subplots()

    sns.barplot(

        data=plot_data,

        x="history_status",

        y="value",

        hue="metric",

        palette=[

            NEUTRAL_COLOR,

            PRIMARY_COLOR

        ],

        errorbar=None,

        ax=ax

    )

    ax.set_title(
        "Predictive Performance by Coupon History"
    )

    ax.set_xlabel("Historical Evidence")
    ax.set_ylabel("Percentage (%)")

    fig.tight_layout()

    return fig


# 15.9. Feature importance
def plot_feature_importance(importance_results):

    data = (

        importance_results.head(15)

        .sort_values("importance_mean")

    )

    colors = [

        PRIMARY_COLOR

        if value >= 0

        else SECONDARY_COLOR

        for value in data["importance_mean"]

    ]

    fig, ax = plt.subplots()

    ax.barh(

        data["feature"],

        data["importance_mean"],

        xerr=data["importance_std"],

        color=colors,

        alpha=0.85

    )

    ax.axvline(

        0,

        color=NEUTRAL_COLOR,

        linestyle="--"

    )

    ax.set_title(
        "Top 15 Predictive Features"
    )

    ax.set_xlabel(
        "Decrease in Average Precision After Permutation"
    )

    fig.tight_layout()

    return fig


# 15.10. Generate evaluation figures
def generate_evaluation_visualizations(

    predictions,

    comparison,

    budget_results,

    campaign_results,

    cold_start_results,

    importance_results

):

    print("\nEVALUATION VISUALIZATIONS")

    figures = {

        "Precision-Recall Curve":

            plot_precision_recall(predictions),

        "ROC Curve":

            plot_roc_curve(predictions),

        "Probability Calibration":

            plot_calibration(predictions),

        "Strategy Comparison":

            plot_strategy_comparison(comparison),

        "Cumulative Gains":

            plot_cumulative_gains(budget_results),

        "Budget Lift":

            plot_budget_lift(budget_results),

        "Campaign Performance":

            plot_campaign_performance(campaign_results),

        "Cold-Start Performance":

            plot_cold_start(cold_start_results),

        "Feature Importance":

            plot_feature_importance(importance_results)

    }

    for name in figures:

        print(f"{name}: generated")

    return figures

# 16. FINAL EVALUATION VERIFICATION
def verify_evaluation(

    predictions,

    comparison,

    budget_results,

    campaign_results,

    figures

):

    print("\nFINAL EVALUATION VERIFICATION")

    total_redemptions = predictions[
        TARGET_COLUMN
    ].sum()

    full_budget = budget_results[

        np.isclose(
            budget_results["selection_rate"],
            1.0
        )

    ]

    expected_strategies = (
        len(STRATEGY_COLUMNS) + 1
    )

    equal_budgets = (

        budget_results.groupby(
            "selection_rate"
        )

        ["selected_offers"]

        .nunique()

        .eq(1)

        .all()

    )

    checks = {

        "Observed evaluation outcomes available":

            predictions[TARGET_COLUMN].notna().all(),

        "Unique evaluation offers":

            not predictions["id"].duplicated().any(),

        "Equal commercial selection budgets":

            equal_budgets,

        "Valid precision values":

            budget_results["precision"]
            .between(0, 1).all(),

        "Valid recall values":

            budget_results["recall"]
            .between(0, 1).all(),

        "Valid selection volumes":

            budget_results["selected_offers"]
            .between(1, len(predictions)).all(),

        "Captured redemptions within observed total":

            budget_results["captured_redemptions"]
            .between(0, total_redemptions).all(),

        "All strategy-budget combinations available":

            len(budget_results)

            == len(SELECTION_RATES)
            * expected_strategies,

        "All strategies evaluated at full budget":

            len(full_budget)
            == expected_strategies,

        "Full budget selects all offers":

            full_budget["selected_offers"]
            .eq(len(predictions)).all(),

        "Full budget captures all redemptions":

            np.allclose(

                full_budget["captured_redemptions"],

                total_redemptions

            ),

        "Full budget lift equals one":

            np.allclose(

                full_budget["lift"],

                1

            ),

        "Campaign evaluation preserves all offers":

            campaign_results["total_offers"].sum()
            == len(predictions),

        "Campaign evaluation preserves all redemptions":

            campaign_results["observed_redemptions"].sum()
            == total_redemptions,

        "Default strategy comparison available":

            len(comparison) == expected_strategies,

        "All evaluation figures generated":

            len(figures) == 9

    }

    for name, result in checks.items():

        status = "OK" if result else "FAILED"

        print(f"{name}: {status}")

        if not result:

            raise ValueError(

                f"Evaluation verification failed: {name}"

            )

    print("\nFinal evaluation verification: OK")

# 17. FINAL COMMERCIAL ASSESSMENT
def summarize_evaluation(comparison):

    print("\nFINAL COMMERCIAL ASSESSMENT")

    predictive = comparison[

        comparison["strategy"]

        == PREDICTIVE_STRATEGY

    ].iloc[0]

    random = comparison[

        comparison["strategy"]

        == "Random Selection"

    ].iloc[0]

    best_result = comparison[
        "captured_redemptions"
    ].max()

    best_strategies = comparison[

        np.isclose(

            comparison["captured_redemptions"],

            best_result

        )

    ]["strategy"].tolist()

    print(

        f"Best observed selection strategy: "

        f"{', '.join(best_strategies)}"

    )

    print(

        f"Selection budget: "

        f"{predictive['selection_rate']:.0%}"

    )

    print(

        f"Selected offers: "

        f"{predictive['selected_offers']:,.0f}"

    )

    print(

        f"Predictive strategy captured redemptions: "

        f"{predictive['captured_redemptions']:.0f}"

    )

    print(

        f"Random strategy average captured redemptions: "

        f"{random['captured_redemptions']:.2f}"

    )

    print(

        f"Additional captured redemptions vs random: "

        f"{predictive['additional_captured_redemptions']:.2f}"

    )

    print(

        f"Relative performance vs random: "

        f"{predictive['relative_to_random']:.4f}x"

    )

    print(

        f"Predictive strategy precision: "

        f"{predictive['precision'] * 100:.4f}%"

    )

    print(

        f"Predictive strategy recall: "

        f"{predictive['recall'] * 100:.4f}%"

    )

    print(

        f"Predictive strategy lift: "

        f"{predictive['lift']:.4f}"

    )

    if (

        predictive["captured_redemptions"]

        > random["captured_redemptions"]

    ):

        print(

            "The predictive strategy captured more "

            "observed redemptions than random selection."

        )

    elif np.isclose(

        predictive["captured_redemptions"],

        random["captured_redemptions"]

    ):

        print(

            "The predictive strategy matched "

            "the random selection baseline."

        )

    else:

        print(

            "The predictive strategy did not outperform "

            "random selection at the selected budget."

        )

    if PREDICTIVE_STRATEGY in best_strategies:

        print(

            "The predictive strategy achieved "

            "the highest observed result or tied for first."

        )

    else:

        print(

            "An alternative selection strategy achieved "

            "a higher observed result."

        )

    print(

        "\nInterpretation: These results evaluate retrospective "

        "offer prioritization, not causal marketing effects."

    )

# 18. MAIN EXECUTION
def main(

    modelling_results=None,

    show_plots=True

):

    print(

        "\nMODEL EVALUATION STARTED"

    )

    configure_visualizations()

    # Reuse existing modelling results when available.

    if modelling_results is None:

        modelling_results = run_modelling()

    predictions = prepare_evaluation_data(

        modelling_results

    )

    predictive_metrics = (

        evaluate_predictive_performance(

            predictions

        )

    )

    calibration_summary, calibration_groups = (

        evaluate_calibration(

            predictions,

            modelling_results

        )

    )

    budget_results = evaluate_selection_budgets(

        predictions

    )

    comparison = budget_results[

        np.isclose(

            budget_results["selection_rate"],

            DEFAULT_SELECTION_RATE

        )

    ].copy()

    comparison = comparison.sort_values(

        "captured_redemptions",

        ascending=False

    ).reset_index(drop=True)

    campaign_results = (

        evaluate_campaign_performance(

            predictions

        )

    )

    segment_results = evaluate_segments(

        predictions

    )

    cold_start_results = evaluate_cold_start(

        predictions

    )

    importance_results = (

        evaluate_feature_importance(

            predictions,

            modelling_results

        )

    )

    figures = generate_evaluation_visualizations(

        predictions,

        comparison,

        budget_results,

        campaign_results,

        cold_start_results,

        importance_results

    )

    verify_evaluation(

        predictions,

        comparison,

        budget_results,

        campaign_results,

        figures

    )

    summarize_evaluation(comparison)

    print(

        "\nMODEL EVALUATION COMPLETED"

    )

    if show_plots:

        plt.show()

    return {

        "Modelling Results": modelling_results,

        "Evaluation Data": predictions,

        "Predictive Metrics": predictive_metrics,

        "Calibration Summary": calibration_summary,

        "Calibration Groups": calibration_groups,

        "Strategy Comparison": comparison,

        "Budget Results": budget_results,

        "Campaign Results": campaign_results,

        "Segment Results": segment_results,

        "Cold Start Results": cold_start_results,

        "Feature Importance": importance_results,

        "Figures": figures

    }


if __name__ == "__main__":

    main()
