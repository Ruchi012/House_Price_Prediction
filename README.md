# California House Price Prediction Dashboard 🏠📈

An industry-level, end-to-end Machine Learning project that analyzes California housing data and provides property price estimations. Built with a modular Python backend and an interactive Streamlit frontend.

---

## 🌟 Key Features

1. **Multi-page Sidebar Navigation:** Experience a cohesive workflow through 9 integrated pages (Home, Dataset, Data Cleaning, EDA, Insights, Model Training, Evaluation, Predict House Price, and About).
2. **Interactive EDA (Plotly):** Explore dynamic, responsive geographic maps, correlation heatmaps, feature distplots, boxplots, and scatter plots.
3. **Robust Data Preprocessing:** Real-time data cleaning, duplicate removals, median imputation for missing features (`total_bedrooms`), and Categorical One-Hot Encoding.
4. **Fitted Model Equation:** Translates trained coefficients into a readable mathematical formula.
5. **Real-time Single Property Predictor:** User inputs are analyzed dynamically, including Z-score outlier notifications.
6. **95% Confidence Interval Forecasts:** Provides prediction intervals based on the evaluation test set RMSE.
7. **Batch Predictions CSV Engine:** Upload a batch file of property details, predict values in bulk, and download the formatted output CSV.
8. **Interactive UI Model Retraining:** Retrain models dynamically through the UI.
9. **Polished Dark Theme styling:** Custom CSS cards, glassmorphic styles, responsive components, and modern typography.

---

## 📂 Project Directory Structure

```
HousePricePrediction/
│
├── app.py                     # Main Streamlit dashboard application
├── train_model.py             # Standalone model training and evaluation script
├── housing.csv                # California Housing Prices raw dataset
├── model.pkl                  # Pickled Linear Regression model artifact
├── scaler.pkl                 # Pickled SimpleImputer + StandardScaler artifact
├── encoder.pkl                # Pickled OneHotEncoder artifact
├── requirements.txt           # File listing Python environment dependencies
├── README.md                  # Project documentation (this file)
│
├── utils/
│   ├── preprocess.py          # Data cleaning, scaling, and encoding modules
│   ├── prediction.py          # Inference engine & outlier check modules
│   └── visualization.py       # Interactive Plotly chart builders
│
├── images/
│   └── house_hero.jpg         # Hero cover banner for the dashboard home
│
└── notebooks/
    └── EDA.ipynb              # Jupyter notebook for early research
```

---

## 💻 Tech Stack Used

- **Language:** Python
- **Libraries:**
  - Data Processing: Pandas, NumPy
  - Machine Learning: Scikit-Learn
  - Visualization: Plotly Express, Plotly Graph Objects, Matplotlib, Seaborn
  - Web Application: Streamlit
  - Image Loading: Pillow (PIL)

---

## 🚀 Installation & Setup

Follow these steps to run the application locally on your machine:

### 1. Prerequisites
Ensure you have **Python 3.8+** installed. You can check your version using:
```bash
python --version
```

### 2. Clone/Copy Project Directory
Navigate into the `HousePricePrediction` directory:
```bash
cd HousePricePrediction
```

### 3. Setup Virtual Environment (Recommended)
Create and activate a virtual environment to manage dependencies:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 5. Train Model & Prepare Artifacts
Run the training script to fetch the raw dataset, fit preprocessors, train the Linear Regression model, and generate pickle files:
```bash
python train_model.py
```

### 6. Run the Streamlit Dashboard
Launch the Streamlit app:
```bash
streamlit run app.py
```
The application will open automatically in your default browser at `http://localhost:8501`.

---

## 📊 Model Performance Summary

The Ordinary Least Squares (OLS) Linear Regression model achieved the following performance metrics on the 20% test partition:

| Metric | Test Value | Explanation |
|---|---|---|
| **R² Score** | **0.6254** | Explains 62.54% of target variance. |
| **Adjusted R²** | **0.6243** | Corrected for number of feature columns. |
| **RMSE** | **$70,059.19** | Root Mean Squared Error (average prediction spread). |
| **MAE** | **$50,670.49** | Mean Absolute Error. |

---

## 🔮 Future Improvements

1. **Non-linear Models:** Upgrade the regression engine to **Random Forest Regressor** or **XGBoost Regressor** to capture complex non-linear interactions and improve $R^2$.
2. **Feature Engineering:** Calculate additional features such as `rooms_per_household`, `population_per_household`, and `bedrooms_per_room` which are highly correlated with home prices.
3. **Deployment:** Containerize the application using Docker and deploy to Streamlit Community Cloud or AWS ECS.
