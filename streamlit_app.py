
import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Instacart Reorder Prediction",
    page_icon="🥞",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent

ROSE = "#AD526F"
PINK = "#D98BA0"
PETAL = "#F5DCE4"
BACKGROUND = "#FFF9FA"
PLUM = "#392D38"
MUTED = "#75616C"

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1050px;
            padding-top: 3rem;
            padding-bottom: 3rem;
        }

        h1 {
            letter-spacing: -1.5px;
            font-weight: 700;
        }

        h2, h3 {
            letter-spacing: -0.5px;
        }

        p {
            line-height: 1.65;
        }

        [data-testid="stMetricValue"] {
            color: #AD526F;
            font-weight: 600;
        }

        [data-testid="stMetricLabel"] {
            color: #392D38;
        }

        [data-baseweb="tab-list"] {
            gap: 24px;
        }

        [data-baseweb="tab"] {
            font-size: 15px;
        }

        hr {
            border-color: #F5DCE4;
        }

        a {
            color: #AD526F !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Load model and supporting files
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(
        ROOT / "models/reorder_model.joblib"
    )


@st.cache_data
def load_supporting_data():

    categories = pd.read_csv(
        ROOT / "outputs/product_categories.csv"
    )

    with open(
        ROOT / "outputs/model_metrics.json"
    ) as f:
        metrics = json.load(f)

    with open(
        ROOT / "outputs/evaluation_details.json"
    ) as f:
        details = json.load(f)

    return categories, metrics, details


artifact = load_model()

model = artifact["model"]
features = artifact["features"]

categories, metrics, details = load_supporting_data()

# --------------------------------------------------
# Display helpers
# --------------------------------------------------

def pretty_name(value):
    return str(value).replace("_", " ").title()


def percentage_bar(value, color=ROSE):

    st.markdown(
        f"""
        <div style="
            height: 10px;
            background: {PETAL};
            border-radius: 8px;
            margin: 8px 0 16px 0;
            overflow: hidden;
        ">
            <div style="
                height: 100%;
                width: {value * 100:.2f}%;
                background: {color};
                border-radius: 8px;
            "></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_story(value, question, explanation, term):

    st.markdown(f"**{question}**")

    st.markdown(
        f"""
        <div style="
            font-size: 42px;
            font-weight: 650;
            color: {ROSE};
            line-height: 1.3;
        ">
            {value:.0%}
        </div>
        """,
        unsafe_allow_html=True,
    )

    percentage_bar(value)

    st.write(explanation)

    st.caption(f"Also known as {term}.")


# --------------------------------------------------
# Introduction
# --------------------------------------------------

st.title("Instacart Reorder Prediction")

st.markdown(
    """
    What makes someone buy a product again?

    Understanding customers' purchasing habits can help
    grocery platforms personalize recommendations,
    anticipate demand, and make shopping more convenient.

    Using historical Instacart transaction data, this
    project explores how machine learning can identify
    purchasing patterns and predict whether a customer
    will buy a product again in their next order.
    """
)

prediction_tab, performance_tab, workflow_tab = st.tabs(
    [
        "Make a Prediction",
        "Model Performance",
        "Behind the Scenes",
    ]
)

# --------------------------------------------------
# Prediction
# --------------------------------------------------

with prediction_tab:

    st.write(
        "Imagine you're placing your next grocery order. "
        "Choose a product you've purchased before and "
        "tell us a little about your shopping habits."
    )

    # Product category selection
    left, right = st.columns(2)

    with left:

        department_options = sorted(
            categories["department"].unique()
        )

        default_department = (
            department_options.index("produce")
            if "produce" in department_options
            else 0
        )

        department = st.selectbox(
            "Grocery department",
            department_options,
            index=default_department,
            format_func=pretty_name,
            help="The section of the grocery store.",
        )

    department_categories = categories[
        categories["department"] == department
    ]

    with right:

        aisle = st.selectbox(
            "Product category",
            sorted(
                department_categories["aisle"].unique()
            ),
            format_func=pretty_name,
            help="The type of product you are considering.",
        )

    selected_category = department_categories[
        department_categories["aisle"] == aisle
    ].iloc[0]

    aisle_id = int(selected_category["aisle_id"])

    department_id = int(
        selected_category["department_id"]
    )

    st.divider()

    left, right = st.columns(2, gap="large")

    with left:

        previous_order_count = st.slider(
            "How many grocery orders have you placed?",
            min_value=1,
            max_value=99,
            value=20,
            help=(
                "The total number of orders you have "
                "placed before your upcoming order."
            ),
        )

        # Handle cases where a slider would have
        # identical minimum and maximum values.
        if previous_order_count == 1:

            times_purchased = 1

            st.write(
                "You've purchased this product once."
            )

        else:

            times_purchased = st.slider(
                "How many times have you bought this product?",
                min_value=1,
                max_value=previous_order_count,
                value=min(5, previous_order_count),
                help=(
                    "The number of previous orders "
                    "that included this product."
                ),
            )

        max_orders_ago = (
            previous_order_count - times_purchased
        )

        if max_orders_ago == 0:

            orders_since_last_purchase = 0

            st.write(
                "You bought this product in your "
                "most recent order."
            )

        else:

            orders_since_last_purchase = st.slider(
                "How many orders ago did you last buy it?",
                min_value=0,
                max_value=max_orders_ago,
                value=0,
                help=(
                    "Choose 0 if you bought it in your "
                    "most recent order."
                ),
            )

        # Derive features from purchase history
        last_purchase_order = (
            previous_order_count
            - orders_since_last_purchase
        )

        historical_reorder_rate = (
            (times_purchased - 1) / times_purchased
        )

        cart_options = {
            "One of the first items": 2.0,
            "Among the first few items": 5.0,
            "Around the 10th item": 10.0,
            "Around the 20th item or later": 20.0,
        }

        cart_choice = st.selectbox(
            "When do you typically add this product to your cart?",
            list(cart_options.keys()),
            help=(
                "The original dataset records the order "
                "in which items are added to a cart. "
                "These choices approximate that position."
            ),
        )

        mean_cart_position = cart_options[cart_choice]

    with right:

        days_since_prior_order = st.slider(
            "How many days ago was your last grocery order?",
            min_value=0,
            max_value=30,
            value=7,
            help=(
                "The time between your last grocery "
                "order and your upcoming order."
            ),
        )

        # Use the original day codes to avoid assuming
        # an undocumented weekday mapping.
        day_options = {
            "Day 0": 0,
            "Day 1": 1,
            "Day 2": 2,
            "Day 3": 3,
            "Day 4": 4,
            "Day 5": 5,
            "Day 6": 6,
        }

        next_order_day = st.selectbox(
            "Which day are you shopping?",
            list(day_options.keys()),
            help=(
                "The dataset uses seven numeric day "
                "codes without a confirmed weekday mapping."
            ),
        )

        next_order_dow = day_options[next_order_day]

        hour_options = {
            f"{hour % 12 or 12}:00 "
            f"{'AM' if hour < 12 else 'PM'}": hour
            for hour in range(24)
        }

        selected_hour = st.selectbox(
            "What time are you shopping?",
            list(hour_options.keys()),
            index=12,
        )

        next_order_hour = hour_options[selected_hour]

    # Construct the original model inputs
    input_data = pd.DataFrame(
        [
            {
                "times_purchased": times_purchased,
                "last_purchase_order": last_purchase_order,
                "mean_cart_position": mean_cart_position,
                "historical_reorder_rate": historical_reorder_rate,
                "previous_order_count": previous_order_count,
                "orders_since_last_purchase": orders_since_last_purchase,
                "next_order_dow": next_order_dow,
                "next_order_hour": next_order_hour,
                "days_since_prior_order": days_since_prior_order,
                "aisle_id": aisle_id,
                "department_id": department_id,
            }
        ]
    )

    X = input_data[features].to_numpy(dtype=float)

    score = float(model.predict_proba(X)[0, 1])
    prediction = int(model.predict(X)[0])

    st.divider()

    outcome = (
        "Likely to reorder"
        if prediction == 1
        else "Unlikely to reorder"
    )

    st.markdown(
        f"""
        <div style="
            background: #FAEDF1;
            border-radius: 16px;
            padding: 28px;
            margin-bottom: 16px;
        ">
            <div style="
                color: #392D38;
                font-size: 17px;
                font-weight: 500;
            ">
                {outcome}
            </div>
            <div style="
                font-size: 54px;
                color: #AD526F;
                font-weight: 650;
                line-height: 1.3;
            ">
                {score:.1%}
            </div>
            <div style="
                height: 10px;
                background: #F5DCE4;
                border-radius: 8px;
                margin-top: 14px;
                overflow: hidden;
            ">
                <div style="
                    height: 100%;
                    width: {score * 100:.2f}%;
                    background: #AD526F;
                    border-radius: 8px;
                "></div>
            </div>
            <p style="
                color: #75616C;
                font-size: 14px;
                margin-top: 18px;
                margin-bottom: 0;
            ">
                Model reorder score based on your
                hypothetical shopping habits.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "This score reflects the model's prediction, "
        "not a verified probability of your actual "
        "behavior. The model's probability estimates "
        "have not been calibrated."
    )

    with st.expander("What information does the model use?"):

        st.write(
            "The model uses 11 features describing "
            "purchase frequency, recency, shopping "
            "habits, and product categories."
        )

        st.dataframe(
            input_data.T.rename(columns={0: "Value"}),
            use_container_width=True,
        )

# --------------------------------------------------
# Model performance
# --------------------------------------------------

with performance_tab:

    st.write(
        "To understand how reliable the model is, "
        "we tested it on customers it had never "
        "encountered during training."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Total observations",
        f"{metrics['rows']:,}",
    )

    b.metric(
        "Used for training",
        f"{metrics['train_rows']:,}",
    )

    c.metric(
        "Used for testing",
        f"{metrics['test_rows']:,}",
    )

    training_share = (
        metrics["train_rows"] / metrics["rows"]
    )

    st.markdown(
        f"""
        <div style="
            display: flex;
            height: 18px;
            border-radius: 6px;
            overflow: hidden;
            margin: 10px 0;
        ">
            <div style="
                width: {training_share * 100}%;
                background: #D98BA0;
            "></div>
            <div style="
                width: {(1 - training_share) * 100}%;
                background: #AD526F;
            "></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Each observation represents a customer and a "
        "previously purchased product. Customers were "
        "separated into training and testing groups."
    )

    st.divider()

    accuracy = metrics["accuracy"]
    recall = metrics["recall"]
    precision = metrics["precision"]

    metric_story(
        accuracy,
        "How often was the model right?",
        (
            f"Out of every 100 predictions, approximately "
            f"{accuracy * 100:.0f} were correct."
        ),
        "accuracy",
    )

    st.divider()

    metric_story(
        recall,
        "How many actual reorders did the model catch?",
        (
            f"Out of every 100 products that customers "
            f"actually reordered, the model correctly "
            f"identified approximately {recall * 100:.0f}."
        ),
        "recall",
    )

    st.divider()

    metric_story(
        precision,
        "When the model predicted a reorder, "
        "how often was it right?",
        (
            f"Out of every 100 predicted reorders, "
            f"approximately {precision * 100:.0f} "
            f"actually happened."
        ),
        "precision",
    )

    st.divider()

    st.markdown(
        "**How does it compare to a simple guess?**"
    )

    baseline = details["baseline_accuracy"]

    st.write(
        "Most previously purchased products are not "
        "reordered in the very next grocery order. "
        "A model could therefore achieve high accuracy "
        "by always predicting that nothing will be reordered."
    )

    fig, ax = plt.subplots(figsize=(8, 2.5))

    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    labels = [
        "Always predict no reorder",
        "Logistic regression model",
    ]

    values = [baseline, accuracy]

    bars = ax.barh(
        labels,
        values,
        color=[PINK, ROSE],
        height=0.4,
    )

    for bar, value in zip(bars, values):

        ax.text(
            value + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1%}",
            va="center",
            color=PLUM,
            fontsize=11,
        )

    ax.set_xlim(0, 1.12)
    ax.set_xticks([])
    ax.tick_params(
        axis="y",
        length=0,
        colors=PLUM,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Accuracy alone doesn't tell the whole story. "
        "Always predicting no reorder would miss every "
        "actual reorder. Our model instead attempts "
        "to identify products that customers may want "
        "to purchase again."
    )

    st.divider()

    st.markdown("**What does this mean in practice?**")

    st.write(
        "The model catches many actual reorders, but it "
        "also predicts reorders that never happen. "
        "In a grocery recommendation system, this could "
        "mean suggesting products that customers don't "
        "actually want."
    )

    st.write(
        "Before using this model in a real recommendation "
        "system, I would explore different classifiers, "
        "adjust the prediction threshold, evaluate "
        "recommendation relevance, and improve the "
        "reliability of its probability estimates."
    )

    with st.expander("Explore the technical evaluation"):

        a, b = st.columns(2)

        a.metric(
            "F1 score",
            f"{metrics['f1']:.3f}",
        )

        b.metric(
            "Average precision",
            f"{metrics['average_precision']:.3f}",
        )

        st.write(
            "F1 balances precision and recall. Average "
            "precision summarizes performance across "
            "different prediction thresholds."
        )

        confusion = pd.DataFrame(
            [
                [
                    details["true_negatives"],
                    details["false_positives"],
                ],
                [
                    details["false_negatives"],
                    details["true_positives"],
                ],
            ],
            index=[
                "Actually not reordered",
                "Actually reordered",
            ],
            columns=[
                "Predicted no reorder",
                "Predicted reorder",
            ],
        )

        st.dataframe(
            confusion,
            use_container_width=True,
        )

        st.write(
            "The model uses logistic regression with "
            "balanced class weights, numeric feature "
            "standardization, missing-value imputation, "
            "and one-hot encoding for categorical features."
        )

        st.write(
            "The evaluation uses an 80/20 split by "
            "customer, rather than randomly splitting "
            "individual customer-product observations."
        )

# --------------------------------------------------
# Behind the scenes
# --------------------------------------------------

with workflow_tab:

    st.write(
        "Building a predictive model is only one part "
        "of a machine learning project. The data also "
        "needs to be collected, cleaned, transformed, "
        "stored, and evaluated consistently."
    )

    st.write(
        "This project uses Apache Airflow and LangGraph "
        "to organize these tasks into a reproducible "
        "workflow."
    )

    st.graphviz_chart(
        """
        digraph {
            rankdir=TB;
            bgcolor="transparent";

            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#FAEDF1",
                color="#D98BA0",
                fontcolor="#392D38",
                fontname="Arial",
                margin="0.2,0.12"
            ];

            edge [
                color="#AD526F",
                arrowsize=0.7
            ];

            "Raw grocery data" ->
            "Clean and prepare data" ->
            "PostgreSQL database" ->
            "Data validation" ->
            "Training and testing split" ->
            "Train predictive model" ->
            "Evaluate predictions" ->
            "Save model and results" ->
            "Interactive Streamlit app";
        }
        """
    )

    st.write(
        "Each step has a specific responsibility, "
        "making the workflow easier to maintain, "
        "reproduce, and troubleshoot."
    )

    with st.expander("Explore the LangGraph agents"):

        st.markdown(
            """
            | Agent | Responsibility |
            |---|---|
            | Data Agent | Loads and validates data |
            | Split Agent | Separates training and testing customers |
            | Training Agent | Trains the logistic regression model |
            | Evaluation Agent | Measures predictive performance |
            | Reporting Agent | Saves evaluation results |
            """
        )

        st.write(
            "These agents are deterministic workers, "
            "rather than autonomous LLM-powered agents."
        )

    with st.expander("Explore the technology stack"):

        st.markdown(
            """
            - **Data processing:** Python, pandas, NumPy
            - **Machine learning:** scikit-learn
            - **Database:** PostgreSQL
            - **Orchestration:** Apache Airflow, LangGraph
            - **Infrastructure:** Docker
            - **Deployment:** Streamlit, joblib
            """
        )

        st.write(
            "The public application loads a previously "
            "trained model, so it can generate predictions "
            "without rerunning the original data pipeline."
        )

# --------------------------------------------------
# About the author
# --------------------------------------------------

st.divider()

st.markdown("### About this project")

st.markdown(
    """
    I'm [Tien Le](https://tientl.com), a master's student
    in Interdisciplinary Data Science at Duke University
    with a professional background in data journalism
    and analytics.

    I'm interested in understanding human behavior
    through data and building analytical tools that
    make complex information accessible. I developed
    this project as part of my graduate studies to
    explore the intersection of machine learning,
    data engineering, and automated analytical workflows.
    """
)

st.markdown(
    """
    [Portfolio](https://tientl.com) ·
    [GitHub](https://github.com/tientle) ·
    [LinkedIn](https://www.linkedin.com/in/tientle10/)
    """
)

st.caption(
    "Data source: Instacart Market Basket Analysis dataset. "
    "This is an independent educational project and "
    "is not affiliated with Instacart."
)
