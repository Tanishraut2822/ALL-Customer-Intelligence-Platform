import streamlit as st
import pandas as pd
import pickle

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Customer Intelligence Platform",
    layout="wide"
)

# ======================================================
# LOAD ML MODELS
# ======================================================
@st.cache_resource
def load_ml_models():
    with open("models/churn_rf_pipeline.pkl", "rb") as f:
        churn_model = pickle.load(f)

    with open("models/subscription_status_rf_pipeline.pkl", "rb") as f:
        status_model = pickle.load(f)

    return churn_model, status_model


churn_model, status_model = load_ml_models()

# ======================================================
# LOAD SEGMENT-BASED RECOMMENDER DATA
# ======================================================
@st.cache_resource
def load_segment_recommender():
    with open("models/segment_top_products.pkl", "rb") as f:
        segment_top_products = pickle.load(f)
    return segment_top_products


segment_top_products = load_segment_recommender()

# ======================================================
# LOAD DATA
# ======================================================
orders_df = pd.read_csv("data/raw/E_Commerce_Customer_Insights_and_Churn_Dataset.csv")
segment_df = pd.read_csv("data/processed/customer_segmented_data.csv")

# ======================================================
# SEGMENT EXPLANATIONS (BUSINESS FRIENDLY)
# ======================================================
SEGMENT_EXPLANATIONS = {
    "High-Risk Active": (
        "These customers are currently active but show early signs of churn, "
        "such as increased cancellations or reduced engagement. "
        "They require immediate retention strategies."
    ),
    "High-Value Inactive": (
        "These customers generated high revenue in the past but have become inactive. "
        "They are ideal targets for win-back campaigns and personalized re-engagement."
    ),
    "Low-Value Occasional": (
        "These customers purchase infrequently and contribute low overall value. "
        "They may respond well to onboarding support or targeted promotions."
    ),
    "Loyal High-Engagement": (
        "These are highly engaged and loyal customers with frequent purchases "
        "and strong long-term value. They should be rewarded and retained."
    )
}

# ======================================================
# HELPER FUNCTIONS
# ======================================================
def input_explanation():
    with st.expander("ℹ️ Input Explanation"):
        st.markdown("""
        **Age** – Customer age  
        **Purchase Frequency** – How often customer purchases  
        **Total Orders** – Number of past orders  
        **Cancellations Count** – Number of cancelled subscriptions  
        **Total Order Value** – Total spending  
        **Recency (Days)** – Days since last purchase  
        **Paused Before?** – Whether subscription was paused  
        """)


def segment_based_recommendation(customer_id, top_n=5):
    row = segment_df[segment_df["customer_id"] == customer_id]

    if row.empty:
        return []

    segment = row.iloc[0]["segment_label"]

    purchased_products = set(
        orders_df.loc[
            orders_df["customer_id"] == customer_id,
            "product_name"
        ]
    )

    segment_products = segment_top_products.get(segment, [])

    recommendations = [
        p for p in segment_products if p not in purchased_products
    ]

    return recommendations[:top_n]


# ======================================================
# GENERATIVE AI–STYLE EXPLANATIONS
# ======================================================
def explain_churn(input_df, churn_prob):
    reasons = []

    if input_df["recency_days"].iloc[0] > 60:
        reasons.append("the customer has not made a purchase recently")

    if input_df["cancellations_count"].iloc[0] > 0:
        reasons.append("there is a history of subscription cancellations")

    if input_df["purchase_frequency"].iloc[0] < 5:
        reasons.append("the purchase frequency is low")

    if input_df["paused_flag"].iloc[0] == 1:
        reasons.append("the subscription was previously paused")

    if not reasons:
        reasons.append("the customer shows stable purchasing behavior")

    return (
        f"The model predicts a churn probability of {churn_prob:.1%} "
        f"because " + ", and ".join(reasons) + "."
    )


def explain_status(predicted_status, probs):
    confidence = max(probs)
    return (
        f"The customer is predicted to be **{predicted_status.upper()}** "
        f"with a confidence of {confidence:.1%}. "
        f"This prediction is based on historical purchase behavior, "
        f"subscription activity, and cancellation patterns."
    )


def explain_recommendation(customer_id):
    row = segment_df[segment_df["customer_id"] == customer_id]

    if row.empty:
        return "No explanation available."

    segment = row.iloc[0]["segment_label"]

    return (
        f"These products are recommended because the customer belongs to "
        f"**{segment}**, where customers with similar purchasing behavior "
        f"frequently buy these products."
    )

# ======================================================
# SIDEBAR NAVIGATION
# ======================================================
st.sidebar.title("🔍 Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "📉 Churn Prediction",
        "🔄 Status Prediction",
        "👥 Customer Segmentation",
        "🛍️ Customer Recommendation"
    ]
)

# ======================================================
# HOME
# ======================================================
if page == "🏠 Home":
    st.title("📊 Customer Intelligence Platform")

    st.markdown("""
    This platform combines **Machine Learning**, **Customer Analytics**, and
    **Generative AI–style explanations** to support business decisions.

    ### Key Features
    - Churn Risk Prediction
    - Subscription Status Prediction
    - Customer Segmentation with Business Insights
    - Segment-Aware Product Recommendation
    - Explainable AI Outputs
    """)

# ======================================================
# CHURN PREDICTION
# ======================================================
elif page == "📉 Churn Prediction":
    st.title("📉 Customer Churn Prediction")

    input_explanation()

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        purchase_frequency = st.number_input("Purchase Frequency", 0, 100, 10)
        total_orders = st.number_input("Total Orders", 0, 50, 1)

    with col2:
        cancellations_count = st.number_input("Cancellations Count", 0, 20, 0)
        order_value = st.number_input("Total Order Value", 0.0, 100000.0, 500.0)
        recency_days = st.number_input("Recency (days)", 0, 2000, 30)

    with col3:
        paused_flag = st.selectbox("Paused Before?", [0, 1])
        gender = st.selectbox("Gender", ["Male", "Female"])
        country = st.selectbox("Country", ["USA", "India", "UK", "Germany", "Other"])

    if st.button("Predict Churn Risk"):
        df_input = pd.DataFrame([{
            "age": age,
            "purchase_frequency": purchase_frequency,
            "cancellations_count": cancellations_count,
            "order_value": order_value,
            "total_orders": total_orders,
            "recency_days": recency_days,
            "paused_flag": paused_flag,
            "gender": gender,
            "country": country
        }])

        prob = churn_model.predict_proba(df_input)[0][1]
        threshold = 0.35

        if prob >= threshold:
            st.error("⚠️ High Churn Risk")
        else:
            st.success("✅ Low Churn Risk")

        st.subheader("🧠 AI Explanation")
        st.write(explain_churn(df_input, prob))

# ======================================================
# STATUS PREDICTION
# ======================================================
elif page == "🔄 Status Prediction":
    st.title("🔄 Subscription Status Prediction")

    input_explanation()

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 30, key="s1")
        purchase_frequency = st.number_input("Purchase Frequency", 0, 100, 10, key="s2")
        total_orders = st.number_input("Total Orders", 0, 50, 1, key="s3")

    with col2:
        cancellations_count = st.number_input("Cancellations Count", 0, 20, 0, key="s4")
        order_value = st.number_input("Total Order Value", 0.0, 100000.0, 500.0, key="s5")
        recency_days = st.number_input("Recency (days)", 0, 2000, 30, key="s6")

    with col3:
        paused_flag = st.selectbox("Paused Before?", [0, 1], key="s7")
        gender = st.selectbox("Gender", ["Male", "Female"], key="s8")
        country = st.selectbox("Country", ["USA", "India", "UK", "Germany", "Other"], key="s9")

    if st.button("Predict Status"):
        df_input = pd.DataFrame([{
            "age": age,
            "purchase_frequency": purchase_frequency,
            "cancellations_count": cancellations_count,
            "order_value": order_value,
            "total_orders": total_orders,
            "recency_days": recency_days,
            "paused_flag": paused_flag,
            "gender": gender,
            "country": country
        }])

        pred = status_model.predict(df_input)[0]
        probs = status_model.predict_proba(df_input)[0]

        st.success(f"📌 Predicted Status: **{pred.upper()}**")

        st.subheader("🧠 AI Explanation")
        st.write(explain_status(pred, probs))

# ======================================================
# CUSTOMER SEGMENTATION
# ======================================================
elif page == "👥 Customer Segmentation":
    st.title("👥 Customer Segmentation")

    st.subheader("Customer Distribution")
    st.bar_chart(segment_df["segment_label"].value_counts())

    st.subheader("Segment Characteristics")
    st.dataframe(
        segment_df.groupby("segment_label")[
            ["recency_days", "total_orders", "order_value",
             "purchase_frequency", "cancellations_count"]
        ].mean().round(2)
    )

    st.subheader("🧠 Segment Explanations")

    for segment, description in SEGMENT_EXPLANATIONS.items():
        with st.expander(f"📌 {segment}"):
            st.write(description)

# ======================================================
# SEGMENT-AWARE RECOMMENDATION
# ======================================================
elif page == "🛍️ Customer Recommendation":
    st.title("🛍️ Segment-Aware Product Recommendation")

    customer_ids = segment_df["customer_id"].unique().tolist()

    selected_customer = st.selectbox("Select Customer ID", customer_ids)

    if st.button("Recommend Products"):
        recs = segment_based_recommendation(selected_customer)

        st.subheader("🎯 Recommended Products")

        if recs:
            for i, product in enumerate(recs, 1):
                st.write(f"{i}. {product}")
        else:
            st.warning("No recommendations available.")

        st.subheader("🧠 AI Explanation")
        st.write(explain_recommendation(selected_customer))
