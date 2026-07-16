"""
Visualization module for the House Price Prediction project.
Provides helper functions to generate interactive Plotly visualizations.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from HousePricePrediction.utils.preprocess import NUMERICAL_COLS

# Set default plotly template
THEME_TEMPLATE = "plotly_dark"


def plot_target_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Plots the distribution of the target variable median_house_value.
    """
    fig = px.histogram(
        df,
        x="median_house_value",
        nbins=50,
        marginal="box",
        title="Distribution of Median House Value (Target)",
        labels={"median_house_value": "Median House Value ($)"},
        color_discrete_sequence=["#FF4B4B"],
        template=THEME_TEMPLATE
    )
    fig.update_layout(
        xaxis_title="Median House Value ($)",
        yaxis_title="Count",
        bargap=0.05
    )
    return fig


def plot_income_vs_price(df: pd.DataFrame) -> go.Figure:
    """
    Plots Median Income vs Median House Value with a regression line.
    To ensure speed and responsiveness, we sample 2000 points.
    """
    sample_df = df.sample(n=min(2000, len(df)), random_state=42).copy()
    
    # Calculate simple linear regression line manually to avoid statsmodels dependency
    x = sample_df['median_income'].values
    y = sample_df['median_house_value'].values
    m, c = np.polyfit(x, y, 1)
    
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = m * x_line + c

    # Create scatter
    fig = px.scatter(
        sample_df,
        x="median_income",
        y="median_house_value",
        color="ocean_proximity",
        opacity=0.6,
        title="Median Income vs. Median House Value (Sampled)",
        labels={
            "median_income": "Median Income (Tens of Thousands $)",
            "median_house_value": "Median House Value ($)",
            "ocean_proximity": "Ocean Proximity"
        },
        template=THEME_TEMPLATE
    )
    
    # Add regression line
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode='lines',
            name='Trendline (OLS)',
            line=dict(color='#00FFCC', width=3, dash='dash')
        )
    )
    
    fig.update_layout(
        xaxis_title="Median Income ($10,000s)",
        yaxis_title="Median House Value ($)"
    )
    return fig


def plot_ocean_proximity_counts(df: pd.DataFrame) -> go.Figure:
    """
    Plots the frequency of houses based on ocean proximity.
    """
    counts = df['ocean_proximity'].value_counts().reset_index()
    counts.columns = ['ocean_proximity', 'count']
    
    fig = px.pie(
        counts,
        names="ocean_proximity",
        values="count",
        title="Ocean Proximity Category Distribution",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Pastel,
        template=THEME_TEMPLATE
    )
    fig.update_traces(textinfo='percent+label', pull=[0.05] * len(counts))
    return fig


def plot_geo_map(df: pd.DataFrame) -> go.Figure:
    """
    Geographic scatter plot of coordinates resembling California map.
    """
    # Sample to keep render speed fast, but use enough points to show geographic structure
    sample_df = df.sample(n=min(5000, len(df)), random_state=42).copy()
    
    fig = px.scatter(
        sample_df,
        x="longitude",
        y="latitude",
        color="median_house_value",
        size="population",
        size_max=15,
        opacity=0.5,
        title="California Housing Prices (Geographic Map)",
        labels={
            "longitude": "Longitude",
            "latitude": "Latitude",
            "median_house_value": "House Value ($)",
            "population": "Population"
        },
        color_continuous_scale=px.colors.sequential.Jet,
        template=THEME_TEMPLATE
    )
    fig.update_layout(
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        coloraxis_colorbar=dict(title="House Value ($)")
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Generates a correlation heatmap of numerical features.
    """
    num_df = df[NUMERICAL_COLS + ['median_house_value']].dropna()
    corr_matrix = num_df.corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        title="Correlation Heatmap of Numerical Features",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        template=THEME_TEMPLATE
    )
    fig.update_layout(
        xaxis_title="Features",
        yaxis_title="Features",
        coloraxis_colorbar=dict(title="Correlation")
    )
    return fig


def plot_feature_distribution(df: pd.DataFrame, col: str) -> go.Figure:
    """
    Plots a histogram for a given feature.
    """
    fig = px.histogram(
        df,
        x=col,
        nbins=50,
        marginal="box",
        title=f"Distribution of {col.replace('_', ' ').title()}",
        color_discrete_sequence=["#00CCFF"],
        template=THEME_TEMPLATE
    )
    fig.update_layout(
        xaxis_title=col.replace('_', ' ').title(),
        yaxis_title="Count",
        bargap=0.05
    )
    return fig


def plot_feature_box(df: pd.DataFrame, col: str) -> go.Figure:
    """
    Plots a box plot for a given feature to examine outliers.
    """
    fig = px.box(
        df,
        y=col,
        points="outliers",
        title=f"Box Plot of {col.replace('_', ' ').title()} (Outliers Examination)",
        color_discrete_sequence=["#FF9900"],
        template=THEME_TEMPLATE
    )
    fig.update_layout(
        yaxis_title=col.replace('_', ' ').title()
    )
    return fig


def plot_pair_plot(df: pd.DataFrame, cols: list) -> go.Figure:
    """
    Plots a scatter matrix (pair plot) for selected columns.
    """
    sample_df = df.sample(n=min(1000, len(df)), random_state=42)
    fig = px.scatter_matrix(
        sample_df,
        dimensions=cols,
        color="ocean_proximity",
        title="Pair Plot (Sampled Scatter Matrix)",
        template=THEME_TEMPLATE,
        color_discrete_sequence=px.colors.qualitative.Safe
    )
    fig.update_layout(
        dragmode='select'
    )
    # Hide diagonal labels inside plot area for cleaner looks
    fig.update_traces(diagonal_visible=False)
    return fig


def plot_residuals(y_true, y_pred) -> go.Figure:
    """
    Plots Residuals vs. Fitted values (predicted) to check heteroscedasticity.
    """
    residuals = y_true - y_pred
    
    # Sample points for visualization
    sample_idx = np.random.choice(len(residuals), size=min(2000, len(residuals)), replace=False)
    
    fig = go.Figure()
    
    # Scatter plot of residuals
    fig.add_trace(
        go.Scatter(
            x=y_pred[sample_idx],
            y=residuals[sample_idx],
            mode='markers',
            name='Residuals',
            marker=dict(color='#FF4B4B', opacity=0.5, size=6)
        )
    )
    
    # Horizontal line at 0
    fig.add_trace(
        go.Scatter(
            x=[y_pred.min(), y_pred.max()],
            y=[0, 0],
            mode='lines',
            name='Zero Line',
            line=dict(color='#00FFCC', width=3, dash='dash')
        )
    )
    
    fig.update_layout(
        title="Residuals vs. Fitted (Sampled)",
        xaxis_title="Fitted values (Predicted House Price)",
        yaxis_title="Residuals (Actual - Predicted)",
        template=THEME_TEMPLATE,
        showlegend=True
    )
    return fig


def plot_actual_vs_predicted(y_true, y_pred) -> go.Figure:
    """
    Plots Actual vs Predicted house values.
    """
    sample_idx = np.random.choice(len(y_true), size=min(2000, len(y_true)), replace=False)
    
    fig = go.Figure()
    
    # Scatter plot
    fig.add_trace(
        go.Scatter(
            x=y_true[sample_idx],
            y=y_pred[sample_idx],
            mode='markers',
            name='Predictions',
            marker=dict(color='#00CCFF', opacity=0.5, size=6)
        )
    )
    
    # Identity line (y = x)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction (y=x)',
            line=dict(color='#FF9900', width=3)
        )
    )
    
    fig.update_layout(
        title="Actual vs. Predicted House Prices (Sampled)",
        xaxis_title="Actual Values ($)",
        yaxis_title="Predicted Values ($)",
        template=THEME_TEMPLATE,
        showlegend=True
    )
    return fig
