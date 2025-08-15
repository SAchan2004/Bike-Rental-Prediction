# bike_rental_analysis_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


st.set_page_config(page_title="🚴 Bike Rental Prediction", layout="wide")

st.title("🚴‍♂️ Bike Rental Prediction & Data Analysis")
st.write("Upload your dataset, analyze it with charts, and predict bike rentals using Machine Learning.")

# -----------------------------
# 1. Upload CSV
# -----------------------------
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    # -----------------------------
    # 2. Dataset Info
    # -----------------------------
    st.subheader("🔍 Dataset Information")
    st.write(f"**Rows:** {df.shape[0]} | **Columns:** {df.shape[1]}")
    st.write("**Column Names:**", list(df.columns))
    st.write("**Missing Values:**")
    st.write(df.isnull().sum())

    # -----------------------------
    # 3. Select target column
    # -----------------------------
    target_column = st.selectbox("🎯 Select the target column (rentals count)", df.columns)

    # -----------------------------
    # 4. Data Visualization
    # -----------------------------
    st.subheader("📈 Data Analysis & Visualizations")

    # Correlation heatmap
    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    # Rentals over time (if date column exists)
    date_columns = [col for col in df.columns if "date" in col.lower()]
    if date_columns:
        date_col = date_columns[0]
        st.write(f"### Rentals Over Time ({date_col})")
        if not np.issubdtype(df[date_col].dtype, np.datetime64):
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df_sorted = df.sort_values(by=date_col)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df_sorted[date_col], df_sorted[target_column], marker='o')
        ax.set_xlabel("Date")
        ax.set_ylabel("Rentals")
        st.pyplot(fig)

    # Histogram of rentals
    st.write("### Distribution of Rentals")
    fig, ax = plt.subplots()
    sns.histplot(df[target_column], kde=True, ax=ax, color="skyblue")
    st.pyplot(fig)

    # Scatter plots for each numerical feature
    st.write("### Feature vs Rentals")
    num_features = df.select_dtypes(include=np.number).columns.drop(target_column)
    for col in num_features:
        fig, ax = plt.subplots()
        sns.scatterplot(x=df[col], y=df[target_column], ax=ax)
        ax.set_title(f"{col} vs {target_column}")
        st.pyplot(fig)

    # -----------------------------
    # 5. Train the model
    # -----------------------------
    if st.button("🚀 Train Model"):
        X = df.drop(columns=[target_column])
        X = pd.get_dummies(X, drop_first=True)  # Handle categoricals
        y = df[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        st.subheader("📊 Model Performance")
        st.write(f"**RMSE:** {rmse:.2f}")
        st.write(f"**R² Score:** {r2:.2f}")

        # -----------------------------
        # 6. Prediction section
        # -----------------------------
        st.subheader("🔮 Make a Prediction")
        input_data = {}
        for feature in X.columns:
            input_data[feature] = st.number_input(f"{feature}", value=0.0)

        input_df = pd.DataFrame([input_data])

        if st.button("Predict Rentals"):
            prediction = model.predict(input_df)[0]
            st.success(f"Predicted Rentals: {prediction:.0f}")

else:
    st.info("Please upload a CSV file to get started.")
