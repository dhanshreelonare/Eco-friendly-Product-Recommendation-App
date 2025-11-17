import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------------------
# PAGE CONFIG
# -----------------------------------------
st.set_page_config(
    page_title="Eco-Friendly Product Recommender",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .big-title {
        font-size: 40px !important;
        color:  #2e7d32;
        font-weight: 800;
    }
    .subtitle {
        font-size: 18px !important;
        color: #4caf50;
    }
    .product-card {
        padding: 15px;
        border-radius: 12px;
        background-color:#1b5e20;
        box-shadow: 0 4px 8px rgba(0,0,0,0.08);
        margin-bottom: 10px;
        transition: 0.3s;
    }
    .product-card:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    </style>
""", unsafe_allow_html=True)


# -----------------------------------------
# LOAD DATA
# -----------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("eco_friendly_products_2000.csv")

df = load_data()

# -----------------------------------------
# SIDEBAR
# -----------------------------------------
st.sidebar.title("🌱 Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["Home", "Visualizations", "Model Training", "Recommendations"]
)

st.sidebar.markdown("---")
st.sidebar.info("Developed in Streamlit 🌿")

# -----------------------------------------
# HOME PAGE
# -----------------------------------------
if page == "Home":
    st.markdown("<h1 class='big-title'>🌿 Eco-Friendly Product Recommendation System</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>AI-powered sustainable product suggestions</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.subheader("📌 Dataset Preview")
    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Products", df.shape[0])
    col2.metric("Avg Rating", round(df["rating"].mean(), 2))
    col3.metric("Avg Carbon Footprint", round(df["carbon_footprint"].mean(), 2))


# -----------------------------------------
# VISUALIZATION PAGE
# -----------------------------------------
elif page == "Visualizations":
    st.header("📊 Visualizations")
    viz = st.selectbox("Choose a chart:", ["Rating Boxplot", "Price vs Carbon Boxplot", "Rating Distribution"])

    if viz == "Rating Boxplot":
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(x=df["rating"], color='green', ax=ax)
        st.pyplot(fig)

    elif viz == "Price vs Carbon Boxplot":
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(x=df["carbon_footprint"], y=df["price"], ax=ax)
        st.pyplot(fig)

    elif viz == "Rating Distribution":
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df["rating"], bins=25, ax=ax)
        st.pyplot(fig)


# -----------------------------------------
# MODEL TRAINING PAGE
# -----------------------------------------
elif page == "Model Training":
    st.header("🤖 Model Training & Evaluation")

    target = st.selectbox("Select target variable:", ["price", "rating", "carbon_footprint"])
    features = [col for col in df.columns if df[col].dtype != "object" and col != target]

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models
    lr = LinearRegression()
    rf = RandomForestRegressor()

    lr.fit(X_train_scaled, y_train)
    rf.fit(X_train, y_train)

    lr_pred = lr.predict(X_test_scaled)
    rf_pred = rf.predict(X_test)

    # Display Results
    st.subheader("📈 Model Performance")
    st.write("**Linear Regression R²:**", round(r2_score(y_test, lr_pred), 3))
    st.write("**Random Forest R²:**", round(r2_score(y_test, rf_pred), 3))


# -----------------------------------------
# RECOMMENDATION PAGE
# -----------------------------------------
elif page == "Recommendations":
    st.header("🌱 Eco-Friendly Product Recommendations")

    carbon_limit = st.slider("Max Carbon Footprint:", 1, 40, 10)
    min_rating = st.slider("Minimum Rating:", 1.0, 5.0, 3.5)

    filtered = df[(df["carbon_footprint"] <= carbon_limit) & (df["rating"] >= min_rating)]
    filtered = filtered.sort_values("rating", ascending=False).head(10)

    st.subheader("Top Suggested Eco-Friendly Products")

    for _, row in filtered.iterrows():
        st.markdown(
            f"""
            <div class='product-card'>
                <h4>{row['product_name']}</h4>
                <b>Category:</b> {row['category']}<br>
                <b>Brand:</b> {row['brand']}<br>
                ♻️ <b>Recycled:</b> {'Yes' if row['material_recycled'] == 1 else 'No'}<br>
                ⭐ <b>Rating:</b> {row['rating']}<br>
                🌍 <b>Carbon Footprint:</b> {row['carbon_footprint']}<br>
                💰 <b>Price:</b> ₹{row['price']}
            </div>
            """,
            unsafe_allow_html=True
        )
