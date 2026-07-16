"""
Main Streamlit Application for House Price Prediction Dashboard.
Provides multi-page navigation, data visualization, model training, evaluation, and interactive predictions.
"""

import sys
import os

# Add local paths to sys.path to handle module resolution cleanly
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.append(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import io
from PIL import Image
import plotly.express as px

TARGET_COL = "median_house_value"

# Import utility modules
from utils.preprocess import clean_data, fit_preprocessors, transform_data, NUMERICAL_COLS, CATEGORICAL_COLS
from utils.prediction import predict_house_price, load_artifacts
from utils.visualization import (
    plot_target_distribution,
    plot_income_vs_price,
    plot_ocean_proximity_counts,
    plot_geo_map,
    plot_correlation_heatmap,
    plot_feature_distribution,
    plot_feature_box,
    plot_pair_plot,
    plot_residuals,
    plot_actual_vs_predicted
)

# ----------------------------------------------------
# STREAMLIT PAGE CONFIG & STYLE SETUP
# ----------------------------------------------------
st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark-theme aesthetics & glassmorphic cards
st.markdown("""
<style>
    /* Dark dashboard theme variables */
    :root {
        --bg-card: rgba(30, 41, 59, 0.7);
        --border-card: rgba(255, 255, 255, 0.1);
        --accent-color: #00FFCC;
    }
    
    /* Global styles */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Metric Cards */
    .metric-container {
        display: flex;
        justify-content: space-between;
        gap: 15px;
        flex-wrap: wrap;
        margin-bottom: 20px;
    }
    .card {
        background-color: rgba(30, 41, 59, 0.6);
        border-radius: 12px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        text-align: center;
        flex: 1;
        min-width: 200px;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .card:hover {
        transform: translateY(-5px);
        border-color: rgba(0, 255, 204, 0.4);
    }
    .card-title {
        font-size: 14px;
        color: #94A3B8;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .card-value {
        font-size: 32px;
        color: #F8FAFC;
        font-weight: 700;
    }
    .card-sub {
        font-size: 12px;
        color: #00FFCC;
        margin-top: 6px;
        font-weight: 500;
    }
    
    /* Styled header banner */
    .hero-banner {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 40px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 30px;
        position: relative;
        overflow: hidden;
    }
    .hero-title {
        font-size: 36px;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 10px 0;
        background: linear-gradient(90deg, #FFFFFF 0%, #00FFCC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 16px;
        color: #94A3B8;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# SESSION STATE INITIALIZATION
# ----------------------------------------------------
# Load main dataset
if 'dataset' not in st.session_state:
    csv_path = os.path.join(current_dir, 'housing.csv')
    if os.path.exists(csv_path):
        st.session_state['dataset'] = pd.read_csv(csv_path)
    else:
        st.session_state['dataset'] = None

# Initialize trained artifacts
if 'model' not in st.session_state:
    try:
        model, imputer, scaler, encoder = load_artifacts(current_dir)
        st.session_state['model'] = model
        st.session_state['imputer'] = imputer
        st.session_state['scaler'] = scaler
        st.session_state['encoder'] = encoder
    except Exception:
        st.session_state['model'] = None
        st.session_state['imputer'] = None
        st.session_state['scaler'] = None
        st.session_state['encoder'] = None

# ----------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------
def retrain_model_ui():
    """
    Retrains the model from the UI using the current dataset in session state.
    """
    df = st.session_state['dataset']
    if df is None:
        st.error("No dataset available to train the model!")
        return
        
    try:
        # Import train_test_split here
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression
        
        # Clean
        df_clean = clean_data(df)
        
        # Split
        train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=42)
        
        # Fit Preprocessors
        imputer, scaler, encoder = fit_preprocessors(train_df)
        
        # Transform
        X_train, y_train = transform_data(train_df, imputer, scaler, encoder)
        X_test, y_test = transform_data(test_df, imputer, scaler, encoder)
        
        # Train
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluate
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        n = len(y_test)
        p = X_test.shape[1]
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        
        # Coefficients
        coeff_df = pd.DataFrame({
            'Feature': X_train.columns.tolist(),
            'Coefficient': model.coef_
        }).sort_values(by='Coefficient', key=abs, ascending=False)
        
        equation = f"median_house_value = {model.intercept_:,.2f}"
        for idx, row in coeff_df.iterrows():
            coeff_val = row['Coefficient']
            feat_name = row['Feature']
            sign = " + " if coeff_val >= 0 else " - "
            equation += f"{sign}({abs(coeff_val):,.2f} * {feat_name})"
            
        # Attach attributes
        model.r2_ = r2
        model.adj_r2_ = adj_r2
        model.mae_ = mae
        model.mse_ = mse
        model.rmse_ = rmse
        model.intercept_val_ = float(model.intercept_)
        model.coeff_df_ = coeff_df
        model.equation_ = equation
        
        # Save artifacts
        with open(os.path.join(current_dir, 'model.pkl'), 'wb') as f:
            pickle.dump(model, f)
        with open(os.path.join(current_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump((imputer, scaler), f)
        with open(os.path.join(current_dir, 'encoder.pkl'), 'wb') as f:
            pickle.dump(encoder, f)
            
        # Update session state
        st.session_state['model'] = model
        st.session_state['imputer'] = imputer
        st.session_state['scaler'] = scaler
        st.session_state['encoder'] = encoder
        
        return True
    except Exception as e:
        st.error(f"Retraining failed: {str(e)}")
        return False

# ----------------------------------------------------
# NAVIGATION
# ----------------------------------------------------
st.sidebar.markdown("<h2 style='text-align: center; color: #00FFCC;'>🏠 Nav Menu</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select a Page",
    [
        "🏠 Home",
        "📂 Dataset",
        "🧹 Data Cleaning",
        "📊 Exploratory Data Analysis",
        "📈 Insights",
        "🤖 Model Training",
        "📉 Evaluation",
        "💰 Predict House Price",
        "ℹ️ About"
    ]
)

# Display model readiness status in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
if st.session_state['model'] is not None:
    st.sidebar.success("🤖 Model Ready")
    st.sidebar.info(f"Test R² Score: {st.session_state['model'].r2_:.4f}")
    st.sidebar.info(f"Test RMSE: ${st.session_state['model'].rmse_:,.2f}")
else:
    st.sidebar.warning("⚠️ Model Unfitted")

# ----------------------------------------------------
# 🏠 PAGE: HOME
# ----------------------------------------------------
if page == "🏠 Home":
    st.markdown("""
    <div class="hero-banner">
        <h1 class="hero-title">House Price Prediction Dashboard</h1>
        <p class="hero-subtitle">An end-to-end Machine Learning pipeline analyzing California housing data with regression modelling.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Hero Image Display
    hero_img_path = os.path.join(current_dir, 'images', 'house_hero.jpg')
    if os.path.exists(hero_img_path):
        st.image(hero_img_path, width="stretch", caption="Modern Smart Housing Visualization")
        
    st.write("### Project Workflow Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="card">
            <div class="card-title">1. Data Ingestion</div>
            <div class="card-value">10 Columns</div>
            <div class="card-sub">20,640 records loaded</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-title">2. Processing</div>
            <div class="card-value">Impute & Scale</div>
            <div class="card-sub">StandardScaler + OHE</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="card">
            <div class="card-title">3. Analytics & ML</div>
            <div class="card-value">Linear Reg</div>
            <div class="card-sub">Intercept & Coefficients</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("""
    ### About the Project
    This web application implements a fully fledged machine learning solution for real estate valuation. By analyzing geographical coordinates, housing ages, population density, and income metrics, the dashboard offers business intelligence insights and price estimates.
    
    Use the **Nav Menu** on the left to explore the data layers, train models, check evaluation diagnostic plots, and predict house values.
    """)

# ----------------------------------------------------
# 📂 PAGE: DATASET
# ----------------------------------------------------
elif page == "📂 Dataset":
    st.header("📂 Housing Dataset Explorer")
    
    if st.session_state['dataset'] is None:
        st.warning("No dataset loaded. Click below to download standard housing.csv.")
        if st.button("Load Standard Dataset"):
            from train_model import download_dataset
            download_dataset(current_dir)
            st.session_state['dataset'] = pd.read_csv(os.path.join(current_dir, 'housing.csv'))
            st.rerun()
    else:
        df = st.session_state['dataset']
        
        # Action Buttons: Download and Custom Upload
        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            # Download current dataset
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Download Current Dataset (CSV)",
                data=csv_buffer.getvalue(),
                file_name="housing_dataset.csv",
                mime="text/csv"
            )
        with col_btn2:
            # Upload new dataset
            uploaded_file = st.file_uploader("Upload custom CSV dataset", type="csv")
            if uploaded_file is not None:
                try:
                    custom_df = pd.read_csv(uploaded_file)
                    # Simple validation of required columns
                    required_cols = NUMERICAL_COLS + CATEGORICAL_COLS + [TARGET_COL]
                    missing_cols = [c for c in required_cols if c not in custom_df.columns]
                    if missing_cols:
                        st.error(f"Failed to load dataset. Missing required columns: {missing_cols}")
                    else:
                        st.session_state['dataset'] = custom_df
                        st.success("Successfully uploaded and loaded custom dataset!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")

        st.write("### Dataset Preview (First 50 Rows)")
        st.dataframe(df.head(50), width="stretch")
        
        # Shape and Types metadata in columns
        st.write("### Metadata Statistics")
        col_meta1, col_meta2, col_meta3 = st.columns(3)
        with col_meta1:
            st.metric("Total Records (Rows)", f"{df.shape[0]:,}")
            st.metric("Total Features (Columns)", f"{df.shape[1]}")
        with col_meta2:
            st.metric("Missing Value Cells", f"{df.isnull().sum().sum()}")
            st.metric("Duplicate Rows", f"{df.duplicated().sum()}")
        with col_meta3:
            st.metric("Numeric Columns", f"{len(NUMERICAL_COLS)}")
            st.metric("Categorical Columns", f"{len(CATEGORICAL_COLS)}")
            
        st.write("### Detailed Column Attributes & Datatypes")
        col_info_df = pd.DataFrame({
            "Data Type": df.dtypes.astype(str),
            "Non-Null Count": df.notnull().sum(),
            "Null Count": df.isnull().sum(),
            "Null Percentage (%)": (df.isnull().sum() / len(df) * 100).round(2),
            "Unique Values": df.nunique()
        })
        st.table(col_info_df)
        
        st.write("### Numerical Features Descriptive Statistics")
        st.dataframe(df.describe().T, width="stretch")

# ----------------------------------------------------
# 🧹 PAGE: DATA CLEANING
# ----------------------------------------------------
elif page == "🧹 Data Cleaning":
    st.header("🧹 Data Cleaning Pipeline")
    
    if st.session_state['dataset'] is None:
        st.warning("Please load or upload a dataset on the Dataset page first.")
    else:
        df = st.session_state['dataset']
        
        # Original vs Cleaned statistics
        st.write("### Preprocessing Pipeline Breakdown")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("1. Missing Value Check")
            null_counts = df.isnull().sum()
            null_cols = null_counts[null_counts > 0]
            if len(null_cols) > 0:
                st.dataframe(null_cols.reset_index().rename(columns={"index": "Column", 0: "Missing Count"}))
                st.info("💡 **Imputation Strategy:** Any missing values in `total_bedrooms` are replaced with the **Median** value computed from the training dataset. This preserves data volume without introducing bias from outlier values.")
            else:
                st.success("No missing values found in the active dataset.")
                
        with col2:
            st.subheader("2. Duplicate Values Check")
            dup_count = df.duplicated().sum()
            st.metric("Duplicate rows detected", dup_count)
            st.info("💡 **Cleaning Action:** All duplicate rows are dropped instantly during cleaning. Only unique observations are passed down to model training.")

        # Interactive missing values explorer
        st.write("### Imputation Verification Preview")
        missing_rows = df[df['total_bedrooms'].isnull()].head(5)
        if not missing_rows.empty:
            st.write("Rows showing missing `total_bedrooms` in raw dataset:")
            st.dataframe(missing_rows)
            
            # Show how they look after imputation
            median_val = df['total_bedrooms'].median()
            st.write(f"After cleaning & fitting, these missing values are filled with the training median: **{median_val}**.")
            imputed_preview = missing_rows.copy()
            imputed_preview['total_bedrooms'] = imputed_preview['total_bedrooms'].fillna(median_val)
            st.dataframe(imputed_preview)
        else:
            st.success("No rows with missing `total_bedrooms` are present in your current dataset.")
            
        st.write("### 3. Categorical Column Encoding")
        st.markdown(f"The column **`ocean_proximity`** is categorical and contains unique values: `{', '.join(df['ocean_proximity'].unique())}`.")
        st.markdown("""
        To use this column in a Linear Regression model, we transform it using **One-Hot Encoding** (OHE).
        This generates independent binary flag columns:
        - `ocean_proximity_<1H OCEAN`
        - `ocean_proximity_INLAND`
        - `ocean_proximity_ISLAND`
        - `ocean_proximity_NEAR BAY`
        - `ocean_proximity_NEAR OCEAN`
        """)

# ----------------------------------------------------
# 📊 PAGE: EXPLORATORY DATA ANALYSIS
# ----------------------------------------------------
elif page == "📊 Exploratory Data Analysis":
    st.header("📊 Interactive Exploratory Data Analysis")
    
    if st.session_state['dataset'] is None:
        st.warning("Please load or upload a dataset on the Dataset page first.")
    else:
        df = st.session_state['dataset']
        
        tab_geo, tab_income, tab_dist, tab_cat, tab_corr = st.tabs([
            "🗺️ California Map", 
            "💰 Income vs. Price", 
            "📈 Distributions", 
            "🌊 Ocean Proximity", 
            "🔗 Correlations"
        ])
        
        with tab_geo:
            st.subheader("Geographical Distribution")
            st.markdown("This map plots latitude and longitude coordinates. Points are colored by housing prices and sized by population, displaying California's major coastal urban areas.")
            fig_map = plot_geo_map(df)
            st.plotly_chart(fig_map, width="stretch")
            
        with tab_income:
            st.subheader("Median Income vs. Median House Value")
            st.markdown("Median income shows a strong linear correlation with housing prices. Note the price cap boundary at $500,001 on the top edge.")
            fig_income = plot_income_vs_price(df)
            st.plotly_chart(fig_income, width="stretch")
            
        with tab_dist:
            st.subheader("Feature Distributions")
            feature_to_plot = st.selectbox("Select Feature to Visualize:", NUMERICAL_COLS + [TARGET_COL])
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                fig_dist = plot_feature_distribution(df, feature_to_plot)
                st.plotly_chart(fig_dist, width="stretch")
            with col_chart2:
                fig_box = plot_feature_box(df, feature_to_plot)
                st.plotly_chart(fig_box, width="stretch")
                
        with tab_cat:
            st.subheader("Ocean Proximity Category Analysis")
            fig_cat = plot_ocean_proximity_counts(df)
            st.plotly_chart(fig_cat, width="stretch")
            
        with tab_corr:
            st.subheader("Feature Correlation Heatmap & Pair Plot")
            fig_heat = plot_correlation_heatmap(df)
            st.plotly_chart(fig_heat, width="stretch")
            
            st.write("---")
            st.subheader("Interactive Pair Plot Matrix")
            selected_cols = st.multiselect(
                "Select columns to include in pair plot (sample size limited to 1,000 points):",
                NUMERICAL_COLS + [TARGET_COL],
                default=["median_income", "total_rooms", "housing_median_age", "median_house_value"]
            )
            if len(selected_cols) > 1:
                fig_pair = plot_pair_plot(df, selected_cols)
                st.plotly_chart(fig_pair, width="stretch")
            else:
                st.info("Select 2 or more columns to display the pair plot matrix.")

# ----------------------------------------------------
# 📈 PAGE: INSIGHTS
# ----------------------------------------------------
elif page == "📈 Insights":
    st.header("📈 Data & Business Insights")
    
    if st.session_state['dataset'] is None:
        st.warning("Please load or upload a dataset on the Dataset page first.")
    else:
        df = st.session_state['dataset']
        
        # Calculate statistics
        avg_price = df['median_house_value'].mean()
        avg_income = df['median_income'].mean()
        corr_income_price = df['median_income'].corr(df['median_house_value'])
        
        # Group by ocean proximity
        ocean_group = df.groupby('ocean_proximity')['median_house_value'].mean().sort_values(ascending=False).reset_index()
        
        # Group by locations
        expensive_idx = df['median_house_value'].idxmax()
        expensive_loc = df.loc[expensive_idx]
        
        st.write("### Key Statistical Summaries")
        
        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">Average House Price</div>
                <div class="card-value">${avg_price:,.2f}</div>
                <div class="card-sub">Across all regions</div>
            </div>
            """, unsafe_allow_html=True)
        with col_in2:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">Income & Price Correlation</div>
                <div class="card-value">{corr_income_price:.4f}</div>
                <div class="card-sub">Strong positive relationship</div>
            </div>
            """, unsafe_allow_html=True)
        with col_in3:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">Highest Mean Value Area</div>
                <div class="card-value">{ocean_group.iloc[0]['ocean_proximity']}</div>
                <div class="card-sub">Average: ${ocean_group.iloc[0]['median_house_value']:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("---")
        
        st.write("### Generated Insights Report")
        
        # Structured report text
        st.markdown(f"""
        1. **Price Distribution Outliers:** 
           - The dataset's target variable (`median_house_value`) shows a capping effect at exactly **$500,001**. There are **{len(df[df['median_house_value'] >= 500000])}** properties with prices valued at or above this cap. In real-world applications, this represents a right-censored target, which will restrict linear regression from predicting values significantly higher than this cap.
        
        2. **Correlation between Income and Price:**
           - The correlation coefficient is **{corr_income_price:.4f}**, indicating that median household income is by far the strongest predictor of house values. As income levels rise, housing prices increase dramatically.
           
        3. **Ocean Proximity Price Impact:**
           - Location plays a massive role. The average house value sorted by proximity is as follows:
        """)
        st.table(ocean_group.rename(columns={"ocean_proximity": "Ocean Proximity", "median_house_value": "Average Price ($)"}))
        
        st.markdown(f"""
        4. **Geographical Densities:**
           - Costlier homes are highly concentrated along the coastline, specifically in the San Francisco Bay Area and Los Angeles basin. Inland properties are significantly cheaper.
           
        5. **Rooms and Bedrooms Relationships:**
           - `total_rooms` and `total_bedrooms` have high collinearity (correlation of **{df['total_rooms'].corr(df['total_bedrooms']):.4f}**). Adding both as independent features is standard, though multicollinearity is present.
        """)
        
        # Display Feature Importance explanation if model is trained
        st.write("---")
        st.write("### Feature Importance (Linear Coefficients)")
        if st.session_state['model'] is not None:
            model = st.session_state['model']
            coeff_df = model.coeff_df_
            
            fig_importance = px.bar(
                coeff_df,
                x="Feature",
                y="Coefficient",
                color="Coefficient",
                color_continuous_scale="RdBu_r",
                title="Linear Regression Coefficients (Feature Weights)",
                template="plotly_dark"
            )
            st.plotly_chart(fig_importance, width="stretch")
            
            st.markdown("""
            **Understanding Coefficients:**
            - A **positive coefficient** means that as the standardized/ OHE feature increases, the target (`median_house_value`) increases.
            - A **negative coefficient** means that as the feature increases, the target value decreases.
            - In our model, **`median_income`** and locations like **`ocean_proximity_ISLAND`** show massive positive impacts, while being located **`INLAND`** significantly reduces predicted house values.
            """)
        else:
            st.info("Train the model in the Model Training page to view linear feature coefficients here.")

# ----------------------------------------------------
# 🤖 PAGE: MODEL TRAINING
# ----------------------------------------------------
elif page == "🤖 Model Training":
    st.header("🤖 Model Training Dashboard")
    
    if st.session_state['dataset'] is None:
        st.warning("Please load or upload a dataset on the Dataset page first.")
    else:
        df = st.session_state['dataset']
        
        st.write("### Model Specification: Ordinary Least Squares (OLS) Linear Regression")
        st.write("Target Variable: `median_house_value`  |  Training Split: `80%`  |  Test Split: `20%`")
        
        # Button to trigger training
        if st.button("🚀 Train Linear Regression Model"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.text("1/3 Clean and split dataset...")
            progress_bar.progress(30)
            
            status_text.text("2/3 Apply imputation, standard scaling, and OHE encoding...")
            progress_bar.progress(60)
            
            status_text.text("3/3 Train Linear Regression and evaluate metrics...")
            success = retrain_model_ui()
            progress_bar.progress(100)
            
            if success:
                status_text.empty()
                st.success("🎉 Model trained and saved successfully!")
                st.balloons()
            else:
                st.error("Training failed. Please check your data shapes.")

        if st.session_state['model'] is not None:
            model = st.session_state['model']
            
            st.write("---")
            st.subheader("Model Parameters")
            col_eq1, col_eq2 = st.columns([1, 2])
            with col_eq1:
                st.metric("Intercept (Beta 0)", f"${model.intercept_val_:,.2f}")
            with col_eq2:
                st.info("The intercept represents the baseline expected house value when all numerical inputs are at their mean (0 after scaling) and OHE inputs are 0.")
                
            st.write("### Fitted Model Equation")
            st.markdown(f"```\n{model.equation_}\n```")
            
            # Show coefficients table
            st.write("### Coefficients Table")
            st.dataframe(model.coeff_df_, width="stretch")
            
            # Equation explanation
            st.markdown("""
            **Interpretation of Equation:**
            - **Ocean Proximity Island:** Adds ~$117k to baseline value (the most expensive category).
            - **Median Income:** A rise of 1 standard deviation in income is associated with an increase of ~$75k in price.
            - **Ocean Proximity Inland:** Deducts ~$58k from baseline value (the most affordable category).
            """)
        else:
            st.info("Click the button above to train and fit the Linear Regression model.")

# ----------------------------------------------------
# 📉 PAGE: EVALUATION
# ----------------------------------------------------
elif page == "📉 Evaluation":
    st.header("📉 Model Performance & Diagnostic Evaluation")
    
    if st.session_state['model'] is None:
        st.warning("Please train the model on the Model Training page first.")
    else:
        model = st.session_state['model']
        
        # Display Metrics in Beautiful Custom Cards
        st.write("### Test Set Performance Metrics")
        
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        with col_m1:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">R² Score</div>
                <div class="card-value">{model.r2_:.4f}</div>
                <div class="card-sub">Variance Explained</div>
            </div>
            """, unsafe_allow_html=True)
        with col_m2:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">Adjusted R²</div>
                <div class="card-value">{model.adj_r2_:.4f}</div>
                <div class="card-sub">Adjusted for Features</div>
            </div>
            """, unsafe_allow_html=True)
        with col_m3:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">RMSE</div>
                <div class="card-value">${model.rmse_:,.2f}</div>
                <div class="card-sub">Prediction Error</div>
            </div>
            """, unsafe_allow_html=True)
        with col_m4:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">MAE</div>
                <div class="card-value">${model.mae_:,.2f}</div>
                <div class="card-sub">Mean Abs Error</div>
            </div>
            """, unsafe_allow_html=True)
        with col_m5:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">MSE</div>
                <div class="card-value">{model.mse_:.1e}</div>
                <div class="card-sub">Mean Sq Error</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("---")
        st.write("### Model Diagnostics (Plots)")
        
        # We need actual vs predicted y values. Let's recalculate predictions on the test set for diagnostics
        df = st.session_state['dataset']
        if df is not None:
            try:
                from sklearn.model_selection import train_test_split
                df_clean = clean_data(df)
                _, test_df = train_test_split(df_clean, test_size=0.2, random_state=42)
                
                # Transform test data
                X_test, y_test = transform_data(
                    test_df, 
                    st.session_state['imputer'], 
                    st.session_state['scaler'], 
                    st.session_state['encoder']
                )
                y_pred = model.predict(X_test)
                
                col_plot1, col_plot2 = st.columns(2)
                with col_plot1:
                    fig_res = plot_residuals(y_test, y_pred)
                    st.plotly_chart(fig_res, width="stretch")
                    st.caption("Residual Plot: Ideally, residuals should be randomly distributed around the zero line. The clustering at predicted prices around $500k reflects the target price capping.")
                with col_plot2:
                    fig_avp = plot_actual_vs_predicted(y_test, y_pred)
                    st.plotly_chart(fig_avp, width="stretch")
                    st.caption("Actual vs. Predicted Plot: The line represents a perfect prediction (y = x). Closer points to the line represent better predictions.")
            except Exception as e:
                st.error(f"Error rendering diagnostic plots: {str(e)}")

# ----------------------------------------------------
# 💰 PAGE: PREDICT HOUSE PRICE
# ----------------------------------------------------
elif page == "💰 Predict House Price":
    st.header("💰 House Price Predictor")
    
    if st.session_state['model'] is None:
        st.warning("Please train the model on the Model Training page first before attempting predictions.")
    else:
        tab_single, tab_batch = st.tabs(["🏠 Single Property Prediction", "📂 Batch Predictions"])
        
        # 1. Single Property Prediction
        with tab_single:
            st.write("### Input Property Details")
            
            # Grid layout for inputs
            col_inp1, col_inp2, col_inp3 = st.columns(3)
            
            with col_inp1:
                longitude = st.number_input(
                    "Longitude (e.g. -122.23 for Oakland/SF)", 
                    min_value=-125.0, max_value=-114.0, value=-122.23, step=0.01, format="%.2f"
                )
                latitude = st.number_input(
                    "Latitude (e.g. 37.88 for Oakland/SF)", 
                    min_value=32.0, max_value=42.0, value=37.88, step=0.01, format="%.2f"
                )
                housing_median_age = st.slider(
                    "Housing Median Age", 
                    min_value=1, max_value=100, value=41
                )
                
            with col_inp2:
                total_rooms = st.number_input("Total Rooms", min_value=1, max_value=50000, value=880)
                total_bedrooms = st.number_input("Total Bedrooms", min_value=1, max_value=10000, value=129)
                population = st.number_input("Population", min_value=1, max_value=100000, value=322)
                
            with col_inp3:
                households = st.number_input("Households", min_value=1, max_value=30000, value=126)
                median_income = st.number_input(
                    "Median Income ($10,000s, e.g. 8.32 = $83,200)", 
                    min_value=0.1, max_value=20.0, value=8.32, step=0.1
                )
                ocean_proximity = st.selectbox(
                    "Ocean Proximity",
                    ["<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN", "ISLAND"]
                )

            # Trigger prediction
            if st.button("🔮 Predict Estimated Price"):
                input_data = {
                    'longitude': longitude,
                    'latitude': latitude,
                    'housing_median_age': housing_median_age,
                    'total_rooms': total_rooms,
                    'total_bedrooms': total_bedrooms,
                    'population': population,
                    'households': households,
                    'median_income': median_income,
                    'ocean_proximity': ocean_proximity
                }
                
                try:
                    pred, low, high, conf_msg = predict_house_price(
                        input_data,
                        st.session_state['model'],
                        st.session_state['imputer'],
                        st.session_state['scaler'],
                        st.session_state['encoder']
                    )
                    
                    st.write("---")
                    st.write("### Prediction Results")
                    
                    # Highlight estimation in custom CSS container
                    st.markdown(f"""
                    <div style="background-color: rgba(30, 41, 59, 0.9); border: 2px solid #00FFCC; border-radius: 12px; padding: 25px; text-align: center; margin-bottom: 20px;">
                        <h4 style="margin: 0; color: #94A3B8; text-transform: uppercase; font-size: 14px; letter-spacing: 0.1em;">Estimated House Value</h4>
                        <h1 style="margin: 10px 0; color: #00FFCC; font-size: 48px; font-weight: 800;">${pred:,.2f}</h1>
                        <p style="margin: 0; color: #F8FAFC; font-size: 14px;">95% Confidence Interval: <b>${low:,.2f}</b> to <b>${high:,.2f}</b></p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display custom alert message
                    if "⚠️" in conf_msg:
                        st.warning(conf_msg)
                    else:
                        st.success(conf_msg)
                        
                except Exception as e:
                    st.error(f"Prediction Error: {str(e)}")

        # 2. Batch Predictions
        with tab_batch:
            st.write("### Upload Features CSV for Batch Predictions")
            st.markdown("""
            Please upload a CSV file with the following columns:
            `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, `ocean_proximity`
            *(Columns order does not matter)*
            """)
            
            uploaded_batch_file = st.file_uploader("Upload Batch CSV File", type="csv", key="batch_uploader")
            
            if uploaded_batch_file is not None:
                try:
                    batch_df = pd.read_csv(uploaded_batch_file)
                    
                    # Validate columns
                    req_inputs = NUMERICAL_COLS + CATEGORICAL_COLS
                    missing = [col for col in req_inputs if col not in batch_df.columns]
                    
                    if missing:
                        st.error(f"Missing columns: {missing}")
                    else:
                        st.write("### Uploaded Data Preview")
                        st.dataframe(batch_df.head(10), width="stretch")
                        
                        if st.button("Generate Batch Predictions"):
                            # Transform
                            X_batch, _ = transform_data(
                                batch_df,
                                st.session_state['imputer'],
                                st.session_state['scaler'],
                                st.session_state['encoder']
                            )
                            
                            # Predict
                            preds = st.session_state['model'].predict(X_batch)
                            
                            # Append predictions
                            result_df = batch_df.copy()
                            result_df['Predicted_House_Value'] = preds
                            
                            # Calculate lower & upper bounds
                            rmse = getattr(st.session_state['model'], 'rmse_', 50000.0)
                            result_df['Lower_Bound_95'] = (result_df['Predicted_House_Value'] - 1.96 * rmse).clip(lower=0)
                            result_df['Upper_Bound_95'] = result_df['Predicted_House_Value'] + 1.96 * rmse
                            
                            st.write("### Batch Prediction Results")
                            st.dataframe(result_df.head(50), width="stretch")
                            
                            # Download prediction results
                            csv_res = io.StringIO()
                            result_df.to_csv(csv_res, index=False)
                            
                            st.download_button(
                                label="📥 Download Prediction Results (CSV)",
                                data=csv_res.getvalue(),
                                file_name="house_predictions.csv",
                                mime="text/csv"
                            )
                            st.success(f"Successfully processed {len(result_df)} records!")
                except Exception as e:
                    st.error(f"Error processing batch file: {str(e)}")

# ----------------------------------------------------
# ℹ️ PAGE: ABOUT
# ----------------------------------------------------
elif page == "ℹ️ About":
    st.header("ℹ️ Model Architecture & Methodology")
    
    st.markdown("""
    ### Linear Regression Overview
    Linear Regression models the relationship between a dependent target variable ($y$) and one or more independent predictor variables ($X$) by fitting a linear equation.
    
    #### Mathematical Formula
    The general equation for a multiple linear regression model is:
    
    $$y = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + \\dots + \\beta_k x_k + \\epsilon$$
    
    Where:
    - $y$ is the target variable (`median_house_value`).
    - $x_1, x_2, \\dots, x_k$ are the input features (e.g. median income, housing age).
    - $\\beta_0$ is the intercept parameter (baseline constant).
    - $\\beta_1, \\beta_2, \\dots, \\beta_k$ are regression coefficients representing the weight of each feature.
    - $\\epsilon$ is the random error component (residual).
    
    #### Cost Function
    To find the optimal coefficients, the model minimizes the **Mean Squared Error (MSE)** using the Ordinary Least Squares (OLS) method:
    
    $$J(\\beta) = \\frac{1}{2n} \\sum_{i=1}^{n} (h_\\beta(x^{(i)}) - y^{(i)})^2$$
    
    Where $h_\\beta(x)$ is the hypothesis prediction:
    
    $$h_\\beta(x) = \\beta^T x$$
    
    #### Gradient Descent Concept
    While OLS solved analytically using the Normal Equation:
    
    $$\\beta = (X^T X)^{-1} X^T y$$
    
    Iterative algorithms like **Gradient Descent** can also search for the minimum cost function by taking steps in the direction of steepest descent (opposite to gradient):
    
    $$\\beta_j := \\beta_j - \\alpha \\frac{\\partial}{\\partial \\beta_j} J(\\beta)$$
    
    Where $\\alpha$ is the learning rate.
    
    ---
    
    ### Core Linear Regression Assumptions
    To ensure OLS estimators are blue (Best Linear Unbiased Estimators), the following assumptions should ideally hold:
    1. **Linearity:** The relationship between predictors and the target is linear.
    2. **Independence:** Observations are independent of each other (no autocorrelation).
    3. **Homoscedasticity:** Residuals have constant variance across all fitted levels.
    4. **Normality:** Residuals are normally distributed.
    
    ---
    
    ### Advantages & Disadvantages
    
    **Advantages:**
    - Extremely interpretable (coefficients directly convey feature impact).
    - Quick to train and evaluate.
    - No hyperparameters to tune (in baseline OLS).
    
    **Disadvantages:**
    - Assumes linearity, failing to capture complex non-linear structures.
    - Highly sensitive to outliers.
    - Suffers from multicollinearity (when independent features are highly correlated).
    
    ---
    
    ### Real-world Applications
    - **Real Estate Valuation:** Estimating property costs based on features.
    - **Economic Forecasting:** Predicting GDP growth based on spending.
    - **Sales Predictions:** Projecting marketing returns relative to budget.
    """)
