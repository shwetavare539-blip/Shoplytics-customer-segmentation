from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Shoplytics | Customer Segment Predictor",
    page_icon="🛍️",
    layout="centered",
)


# ---------------------------------------------------------
# CUSTOM DESIGN
# ---------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
        }

        .main-title {
            color: #0F172A;
            font-size: 2.4rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }

        .subtitle {
            color: #475569;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }

        .result-card {
            background: white;
            border-left: 7px solid #2563EB;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 4px 18px rgba(15, 23, 42, 0.08);
            margin-top: 1rem;
        }

        .result-label {
            color: #64748B;
            font-size: 0.95rem;
            margin-bottom: 0.25rem;
        }

        .result-value {
            color: #0F172A;
            font-size: 1.7rem;
            font-weight: 800;
        }

        .recommendation {
            color: #334155;
            margin-top: 0.75rem;
            line-height: 1.6;
        }

        div.stButton > button {
            width: 100%;
            border-radius: 10px;
            background-color: #2563EB;
            color: white;
            font-weight: 700;
            border: none;
            padding: 0.7rem;
        }

        div.stButton > button:hover {
            background-color: #1D4ED8;
            color: white;
            border: none;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# LOAD THE TRAINED MODEL
# ---------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "shoplytics_random_forest_segment_classifier.pkl"


@st.cache_resource
def load_model():
    """Load the trained Random Forest model once and reuse it."""
    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------
# BUSINESS RECOMMENDATIONS
# ---------------------------------------------------------
SEGMENT_RECOMMENDATIONS = {
    "Premium Customers": (
        "Retain these high-value customers through loyalty rewards, "
        "priority support, early product access and personalized offers."
    ),
    "Regular Customers": (
        "Use cross-selling, bundles and milestone rewards to increase "
        "their purchase value and move them toward the Premium segment."
    ),
    "Occasional Customers": (
        "Encourage more frequent purchases using reminders, limited-time "
        "offers and relevant product recommendations."
    ),
    "Inactive Customers": (
        "Use controlled win-back campaigns, reactivation discounts and "
        "feedback surveys. Avoid spending heavily on customers who remain inactive."
    ),
}


# ---------------------------------------------------------
# APP HEADER
# ---------------------------------------------------------
st.markdown(
    '<div class="main-title">Shoplytics Customer Segment Predictor</div>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="subtitle">
        Predict whether a customer belongs to the Premium, Regular,
        Occasional or Inactive segment using RFM behaviour.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("What do the inputs mean?"):
    st.markdown(
        """
        **Recency:** Days since the customer's latest purchase. Lower is usually better.  
        **Frequency:** Number of unique successful invoices.  
        **Monetary:** Total amount spent by the customer.
        """
    )


# ---------------------------------------------------------
# CUSTOMER INPUTS
# ---------------------------------------------------------
st.subheader("Enter Customer Details")

recency = st.number_input(
    "Recency (days)",
    min_value=0,
    max_value=5000,
    value=30,
    step=1,
    help="Number of days since the customer's most recent purchase.",
)

frequency = st.number_input(
    "Frequency (number of invoices)",
    min_value=1,
    max_value=10000,
    value=5,
    step=1,
    help="Number of unique successful invoices.",
)

monetary = st.number_input(
    "Monetary value",
    min_value=0.0,
    max_value=10000000.0,
    value=1000.0,
    step=100.0,
    format="%.2f",
    help="Total successful-sales spending by the customer.",
)


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------
if st.button("Predict Customer Segment", type="primary"):
    if not MODEL_PATH.exists():
        st.error(
            "The model file is missing. Add "
            "'shoplytics_random_forest_segment_classifier.pkl' "
            "to the same folder as app.py."
        )
        st.stop()

    try:
        model = load_model()

        customer_data = pd.DataFrame(
            {
                "Recency": [recency],
                "Frequency": [frequency],
                "Monetary": [monetary],
            }
        )

        prediction = model.predict(customer_data)[0]
        recommendation = SEGMENT_RECOMMENDATIONS.get(
            prediction,
            "Review this customer's RFM behaviour and apply a suitable marketing strategy.",
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Customer Segment</div>
                <div class="result-value">{prediction}</div>
                <div class="recommendation">
                    <strong>Recommended Strategy:</strong><br>
                    {recommendation}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(customer_data)[0]
            probability_df = pd.DataFrame(
                {
                    "Segment": model.classes_,
                    "Probability": probabilities,
                }
            ).sort_values("Probability", ascending=False)

            st.subheader("Prediction Confidence")
            st.bar_chart(
                probability_df.set_index("Segment"),
                horizontal=True,
            )

    except Exception as error:
        st.error(
            "The prediction could not be completed. Make sure the model was "
            "created using the same feature names: Recency, Frequency and Monetary."
        )
        st.exception(error)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()
st.caption(
    "Capstone Project: E-commerce Customer Segmentation and Prediction | "
    "Final model: Tuned Random Forest"
)
