
# Install Streamlit before running:
# pip install streamlit pandas numpy matplotlib seaborn scikit-learn plotly

# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Sales Prediction ML",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS FOR MODERN DESIGN
# =========================================================

st.markdown("""
    <style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main background and text */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        color: #2c3e50;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f0f4f8 100%);
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.15);
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9ff 100%);
        border-radius: 20px;
        padding: 25px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(31, 38, 135, 0.15);
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #1a3a52;
        font-weight: 700;
    }
    
    h1 {
        font-size: 2.5em;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 30px;
        font-weight: 600;
        font-size: 1em;
        cursor: pointer;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.4);
    }
    
    /* Input fields */
    .stNumberInput > label, .stSelectbox > label {
        color: #2c3e50;
        font-weight: 600;
    }
    
    input, select, textarea {
        border-radius: 12px !important;
        border: 2px solid #e8eef5 !important;
        padding: 12px !important;
        font-size: 1em !important;
    }
    
    input:focus, select:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
    }
    
    /* Card containers */
    .css-1r6slsn {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9ff 100%);
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.8);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8eef5 100%);
        border-radius: 12px;
        color: #2c3e50;
        font-weight: 600;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 12px;
        background: white;
    }
    </style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_data():
    data = pd.read_csv("Advertising.csv")
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])
    return data

data = load_data()

# Train model (cache for performance)
@st.cache_data
def train_model(data):
    X = data[['TV', 'Radio', 'Newspaper']]
    y = data['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, X_train, X_test, y_train, y_test, y_pred, mae, mse, r2

model, X_train, X_test, y_train, y_test, y_pred, mae, mse, r2 = train_model(data)

# =========================================================
# HERO SECTION & SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <h2 style='color: #667eea; font-size: 1.8em;'>📊 Sales Predictor</h2>
        <p style='color: #666; font-size: 0.9em;'>ML-Powered Advertising Analytics</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    navigation = st.radio(
        "Navigate to:",
        ["🏠 Dashboard", "📈 Analytics", "🔮 Make Prediction", "ℹ️ About"]
    )

# =========================================================
# HERO SECTION
# =========================================================

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    <h1 style='margin-bottom: 10px;'>🎯 Sales Prediction</h1>
    <p style='font-size: 1.2em; color: #666; margin-bottom: 20px;'>
    Advanced Machine Learning Model for Advertising ROI Optimization
    </p>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    '>
        <h3 style='margin: 0; font-size: 2em;'>📊</h3>
        <p style='margin: 10px 0 0 0; font-weight: 600;'>AI-Powered</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# =========================================================
# DASHBOARD PAGE
# =========================================================

if navigation == "🏠 Dashboard":
    
    # Metrics Row
    st.markdown("<h2 style='color: #1a3a52; margin-top: 30px;'>📊 Model Performance</h2>", unsafe_allow_html=True)
    
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    
    with metric_col1:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color: #666; font-size: 0.9em; margin: 0;'>R² Score</p>
            <h2 style='color: #667eea; font-size: 2em; margin: 10px 0;'>{r2:.3f}</h2>
            <p style='color: #999; font-size: 0.85em; margin: 0;'>Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_col2:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color: #666; font-size: 0.9em; margin: 0;'>MAE</p>
            <h2 style='color: #764ba2; font-size: 2em; margin: 10px 0;'>{mae:.2f}</h2>
            <p style='color: #999; font-size: 0.85em; margin: 0;'>Mean Error</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_col3:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color: #666; font-size: 0.9em; margin: 0;'>MSE</p>
            <h2 style='color: #f093fb; font-size: 2em; margin: 10px 0;'>{mse:.2f}</h2>
            <p style='color: #999; font-size: 0.85em; margin: 0;'>Squared Error</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_col4:
        st.markdown(f"""
        <div class='metric-card'>
            <p style='color: #666; font-size: 0.9em; margin: 0;'>Samples</p>
            <h2 style='color: #4facfe; font-size: 2em; margin: 10px 0;'>{len(data)}</h2>
            <p style='color: #999; font-size: 0.85em; margin: 0;'>Dataset Size</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dataset Overview
    st.markdown("<h2 style='color: #1a3a52;'>📋 Dataset Overview</h2>", unsafe_allow_html=True)
    
    ds_col1, ds_col2 = st.columns(2)
    
    with ds_col1:
        st.markdown("<h3 style='color: #2c3e50;'>First 10 Rows</h3>", unsafe_allow_html=True)
        st.dataframe(
            data.head(10),
            use_container_width=True,
            hide_index=False
        )
    
    with ds_col2:
        st.markdown("<h3 style='color: #2c3e50;'>Statistical Summary</h3>", unsafe_allow_html=True)
        st.dataframe(
            data.describe(),
            use_container_width=True
        )
    
    st.markdown("---")
    
    # Correlation Heatmap
    st.markdown("<h2 style='color: #1a3a52;'>🔥 Correlation Analysis</h2>", unsafe_allow_html=True)
    
    fig_corr = go.Figure(data=go.Heatmap(
        z=data.corr().values,
        x=data.corr().columns,
        y=data.corr().columns,
        colorscale='RdBu',
        zmid=0,
        text=data.corr().values,
        texttemplate='%{text:.2f}',
        textfont={"size": 11},
        colorbar=dict(
            title="Correlation",
            thickness=20,
            len=0.7
        )
    ))
    
    fig_corr.update_layout(
        title="Feature Correlation Matrix",
        height=500,
        template="plotly_white",
        font=dict(family="Poppins", size=12),
        paper_bgcolor='rgba(245,247,250,0.5)',
        plot_bgcolor='white'
    )
    
    st.plotly_chart(fig_corr, use_container_width=True)

# =========================================================
# ANALYTICS PAGE
# =========================================================

elif navigation == "📈 Analytics":
    
    st.markdown("<h2 style='color: #1a3a52;'>📊 Advanced Analytics</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Scatter Plots
    st.markdown("<h3 style='color: #2c3e50;'>📍 Feature vs Sales Relationship</h3>", unsafe_allow_html=True)
    
    scatter_col1, scatter_col2, scatter_col3 = st.columns(3)
    
    with scatter_col1:
        fig1 = px.scatter(
            data,
            x='TV',
            y='Sales',
            title='TV Budget vs Sales',
            labels={'TV': 'TV Budget ($K)', 'Sales': 'Sales ($K)'},
            color_discrete_sequence=['#667eea']
        )
        fig1.update_layout(
            height=400,
            template="plotly_white",
            font=dict(family="Poppins"),
            paper_bgcolor='rgba(245,247,250,0.5)',
            hovermode='closest'
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with scatter_col2:
        fig2 = px.scatter(
            data,
            x='Radio',
            y='Sales',
            title='Radio Budget vs Sales',
            labels={'Radio': 'Radio Budget ($K)', 'Sales': 'Sales ($K)'},
            color_discrete_sequence=['#764ba2']
        )
        fig2.update_layout(
            height=400,
            template="plotly_white",
            font=dict(family="Poppins"),
            paper_bgcolor='rgba(245,247,250,0.5)',
            hovermode='closest'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    with scatter_col3:
        fig3 = px.scatter(
            data,
            x='Newspaper',
            y='Sales',
            title='Newspaper Budget vs Sales',
            labels={'Newspaper': 'Newspaper Budget ($K)', 'Sales': 'Sales ($K)'},
            color_discrete_sequence=['#f093fb']
        )
        fig3.update_layout(
            height=400,
            template="plotly_white",
            font=dict(family="Poppins"),
            paper_bgcolor='rgba(245,247,250,0.5)',
            hovermode='closest'
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    st.markdown("---")
    
    # Actual vs Predicted
    st.markdown("<h3 style='color: #2c3e50;'>🎯 Model Predictions</h3>", unsafe_allow_html=True)
    
    pred_col1, pred_col2 = st.columns(2)
    
    with pred_col1:
        fig_pred = px.scatter(
            x=y_test,
            y=y_pred,
            title='Actual vs Predicted Sales',
            labels={'x': 'Actual Sales ($K)', 'y': 'Predicted Sales ($K)'},
            color_discrete_sequence=['#4facfe']
        )
        fig_pred.add_trace(go.Scatter(
            x=[y_test.min(), y_test.max()],
            y=[y_test.min(), y_test.max()],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', width=2, dash='dash')
        ))
        fig_pred.update_layout(
            height=400,
            template="plotly_white",
            font=dict(family="Poppins"),
            paper_bgcolor='rgba(245,247,250,0.5)',
            hovermode='closest'
        )
        st.plotly_chart(fig_pred, use_container_width=True)
    
    with pred_col2:
        # Residuals
        residuals = y_test.values - y_pred
        fig_residuals = px.histogram(
            x=residuals,
            nbins=20,
            title='Prediction Residuals Distribution',
            labels={'x': 'Residuals', 'count': 'Frequency'},
            color_discrete_sequence=['#764ba2']
        )
        fig_residuals.update_layout(
            height=400,
            template="plotly_white",
            font=dict(family="Poppins"),
            paper_bgcolor='rgba(245,247,250,0.5)',
            hovermode='closest'
        )
        st.plotly_chart(fig_residuals, use_container_width=True)
    
    st.markdown("---")
    
    # Feature Importance
    st.markdown("<h3 style='color: #2c3e50;'>⭐ Feature Importance</h3>", unsafe_allow_html=True)
    
    importance_data = pd.DataFrame({
        'Feature': X_train.columns,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', ascending=False)
    
    fig_importance = px.bar(
        importance_data,
        x='Feature',
        y='Coefficient',
        title='Model Coefficients - Feature Impact',
        labels={'Coefficient': 'Coefficient Value'},
        color='Coefficient',
        color_continuous_scale='Viridis'
    )
    fig_importance.update_layout(
        height=400,
        template="plotly_white",
        font=dict(family="Poppins"),
        paper_bgcolor='rgba(245,247,250,0.5)',
        showlegend=False
    )
    st.plotly_chart(fig_importance, use_container_width=True)

# =========================================================
# PREDICTION PAGE
# =========================================================

elif navigation == "🔮 Make Prediction":
    
    st.markdown("<h2 style='color: #1a3a52;'>🔮 Make Your Prediction</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("""
    <div style='
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border-radius: 15px;
        padding: 20px;
        border-left: 4px solid #667eea;
        margin-bottom: 30px;
    '>
        <p style='color: #2c3e50; margin: 0;'>
        <strong>💡 Tip:</strong> Enter your advertising budget (in thousands) for different channels 
        to get an instant sales prediction using our ML model.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    pred_col1, pred_col2, pred_col3 = st.columns(3)
    
    with pred_col1:
        tv_budget = st.number_input(
            "📺 TV Budget ($K)",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=1.0,
            help="Enter TV advertising budget in thousands"
        )
    
    with pred_col2:
        radio_budget = st.number_input(
            "📻 Radio Budget ($K)",
            min_value=0.0,
            max_value=50.0,
            value=20.0,
            step=1.0,
            help="Enter Radio advertising budget in thousands"
        )
    
    with pred_col3:
        news_budget = st.number_input(
            "📰 Newspaper Budget ($K)",
            min_value=0.0,
            max_value=50.0,
            value=15.0,
            step=1.0,
            help="Enter Newspaper advertising budget in thousands"
        )
    
    st.markdown("---")
    
    # Predict Button
    if st.button("🚀 Generate Prediction", use_container_width=True, type="primary"):
        
        new_data = [[tv_budget, radio_budget, news_budget]]
        prediction = model.predict(new_data)[0]
        
        st.markdown("<h3 style='color: #1a3a52; text-align: center; margin-top: 30px;'>📊 Prediction Result</h3>", unsafe_allow_html=True)
        
        result_col1, result_col2, result_col3 = st.columns([1, 2, 1])
        
        with result_col2:
            st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 20px;
                padding: 40px;
                text-align: center;
                color: white;
                box-shadow: 0 12px 40px rgba(102, 126, 234, 0.3);
            '>
                <p style='font-size: 0.9em; opacity: 0.9; margin: 0;'>Predicted Sales</p>
                <h1 style='font-size: 3em; margin: 20px 0; color: white;'>${prediction:.2f}K</h1>
                <p style='font-size: 0.85em; opacity: 0.8; margin: 0;'>Based on your budget allocation</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Budget Summary
        st.markdown("<h4 style='color: #2c3e50; margin-top: 30px;'>📋 Your Budget Summary</h4>", unsafe_allow_html=True)
        
        budget_data = pd.DataFrame({
            'Channel': ['📺 TV', '📻 Radio', '📰 Newspaper', '💰 Total'],
            'Budget ($K)': [tv_budget, radio_budget, news_budget, tv_budget + radio_budget + news_budget],
            'Percentage': [
                f'{(tv_budget/(tv_budget + radio_budget + news_budget)*100):.1f}%' if (tv_budget + radio_budget + news_budget) > 0 else '0%',
                f'{(radio_budget/(tv_budget + radio_budget + news_budget)*100):.1f}%' if (tv_budget + radio_budget + news_budget) > 0 else '0%',
                f'{(news_budget/(tv_budget + radio_budget + news_budget)*100):.1f}%' if (tv_budget + radio_budget + news_budget) > 0 else '0%',
                '100%'
            ]
        })
        
        st.dataframe(budget_data, use_container_width=True, hide_index=True)
        
        # Budget Breakdown Chart
        budget_chart = px.pie(
            values=[tv_budget, radio_budget, news_budget],
            names=['📺 TV', '📻 Radio', '📰 Newspaper'],
            title='Budget Allocation Breakdown',
            color_discrete_sequence=['#667eea', '#764ba2', '#f093fb']
        )
        budget_chart.update_layout(
            height=400,
            template="plotly_white",
            font=dict(family="Poppins"),
            paper_bgcolor='rgba(245,247,250,0.5)'
        )
        
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.plotly_chart(budget_chart, use_container_width=True)
        
        with col_chart2:
            # Historical comparison
            st.markdown("<h4 style='color: #2c3e50;'>📊 Dataset Statistics</h4>", unsafe_allow_html=True)
            
            stats_text = f"""
            **Average Sales:** ${data['Sales'].mean():.2f}K
            
            **Min Sales:** ${data['Sales'].min():.2f}K
            
            **Max Sales:** ${data['Sales'].max():.2f}K
            
            **Std Deviation:** ${data['Sales'].std():.2f}K
            
            **Your Prediction:** ${prediction:.2f}K
            """
            
            st.info(stats_text)

# =========================================================
# ABOUT PAGE
# =========================================================

elif navigation == "ℹ️ About":
    
    st.markdown("# ℹ️ About This Project")
    st.markdown("---")
    
    # Main Overview
    with st.container():
        st.subheader("🎯 Project Overview")
        st.write("""
        This Sales Prediction application uses **Machine Learning** (Linear Regression) 
        to predict product sales based on advertising budgets spent across different channels: TV, Radio, and Newspaper.
        
        The model analyzes historical relationships between advertising spending and sales outcomes, 
        enabling businesses to make **data-driven decisions** about budget allocation 
        and marketing strategy optimization.
        """)
    
    st.markdown("---")
    
    # How It Works
    with st.container():
        st.subheader("📊 How It Works")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Data Input:** The model learns from historical advertising and sales data (200 observations)")
            st.write("**Model Training:** Linear Regression algorithm identifies patterns and relationships")
        with col2:
            st.write("**Predictions:** Uses learned patterns to predict future sales based on budget allocation")
            st.write("**Optimization:** Helps optimize advertising spending for maximum ROI")
    
    st.markdown("---")
    
    # Key Metrics
    with st.container():
        st.subheader("📈 Key Metrics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write("**R² Score**")
            st.write("Measures how well model explains sales (0-1, higher is better)")
        with col2:
            st.write("**MAE**")
            st.write("Mean Absolute Error - average prediction error in thousands")
        with col3:
            st.write("**MSE**")
            st.write("Mean Squared Error - penalizes larger errors more heavily")
    
    st.markdown("---")
    
    # Technologies
    with st.container():
        st.subheader("🛠️ Technologies Used")
        tech_cols = st.columns(5)
        technologies = [
            ("🐍 Python", "Core ML & Data"),
            ("⚡ Streamlit", "Web Framework"),
            ("🤖 Scikit-learn", "ML Library"),
            ("🐼 Pandas", "Data Analysis"),
            ("📊 Plotly", "Visualizations")
        ]
        for col, (tech_name, tech_desc) in zip(tech_cols, technologies):
            with col:
                st.write(f"**{tech_name}**")
                st.write(f"*{tech_desc}*")
    
    st.markdown("---")
    
    # Key Insights
    with st.container():
        st.subheader("💡 Key Insights")
        st.write("""
        Advertising budget allocation significantly impacts sales. Different channels have varying levels of 
        influence on sales, which the model captures through feature coefficients. 
        **TV advertising** typically shows the strongest impact on sales, followed by **Radio** and **Newspaper**. 
        Use the Analytics section to explore these relationships in detail.
        """)
    
    
    st.markdown("---")
    
    # Dataset Details
    with st.container():
        st.subheader("📚 Dataset Information")
        dataset_info = {
            "📍 Source": "Advertising dataset (200 marketing campaigns)",
            "🎯 Features": "TV, Radio, and Newspaper budgets (in thousands)",
            "💰 Target": "Sales revenue (in thousands)",
            "📊 Train/Test Split": "80% training (160 samples), 20% testing (40 samples)",
            "✅ Data Quality": "No missing values, normalized for analysis"
        }
        for key, value in dataset_info.items():
            st.write(f"**{key}:** {value}")
    
    st.markdown("---")
    
    # Use Cases
    with st.container():
        st.subheader("🎯 Use Cases")
        use_cases = [
            "**Budget Planning:** Determine optimal advertising spend across channels",
            "**ROI Analysis:** Understand return on investment for each advertising channel",
            "**Sales Forecasting:** Predict sales outcomes based on marketing budgets",
            "**Marketing Strategy:** Optimize channel allocation for maximum impact",
            "**Business Planning:** Make data-driven decisions for growth"
        ]
        for use_case in use_cases:
            st.write(f"• {use_case}")
    
    st.markdown("---")
    
    # Model Specifications
    with st.container():
        st.subheader("🔬 Model Specifications")
        st.write("**Algorithm:** Linear Regression (OLS - Ordinary Least Squares)")
        st.write("**Model Equation:** Sales = β₀ + β₁(TV) + β₂(Radio) + β₃(Newspaper)")
        st.write("""
        The coefficients (β) represent how much each advertising channel contributes to sales growth. 
        A higher coefficient value indicates stronger influence on sales outcomes.
        """)
        
        st.subheader("📖 How to Interpret Results")
        interpretation_guide = [
            "**High R² Score (0.8-1.0):** Model explains most of the sales variation",
            "**Medium R² Score (0.5-0.8):** Model explains moderate variation",
            "**Low R² Score (<0.5):** Consider additional features or models",
            "**Low MAE:** Predictions are accurate and reliable",
            "**Feature Importance:** Shows which channels drive sales most effectively"
        ]
        for item in interpretation_guide:
            st.write(f"• {item}")
    
    st.markdown("---")
    
    # Best Practices
    with st.container():
        st.subheader("💼 Best Practices for Using This Tool")
        best_practices = [
            "**Realistic Budgets:** Use budget values similar to your actual campaigns",
            "**Cross-Reference:** Compare predictions with historical data in the Dashboard",
            "**Explore Analytics:** Review feature relationships before making decisions",
            "**Incremental Testing:** Try small budget adjustments to understand impact",
            "**Regular Updates:** As you collect new data, retrain the model for better accuracy"
        ]
        for practice in best_practices:
            st.write(f"• {practice}")
    
    st.markdown("---")
    
    # FAQ Section
    with st.container():
        st.subheader("❓ Frequently Asked Questions")
        
        with st.expander("Q: Why does the model only use 3 features?", expanded=False):
            st.write("""
            The model focuses on the most influential advertising channels. 
            Additional features (like market trends or seasonality) could improve predictions.
            """)
        
        with st.expander("Q: How accurate are the predictions?", expanded=False):
            st.write("""
            Check the R² score on the Dashboard. Typically 0.9+ indicates very good predictions. 
            The MAE shows average error in thousands.
            """)
        
        with st.expander("Q: Can I use this for my specific product?", expanded=False):
            st.write("""
            This model is trained on general advertising data. For best results, train it on your 
            own historical data.
            """)
        
        with st.expander("Q: What's the difference between MAE and MSE?", expanded=False):
            st.write("""
            MAE is the average error magnitude. MSE penalizes larger errors more heavily, 
            making it sensitive to outliers.
            """)
    
    st.markdown("---")
    
    # Footer
    
    
    st.markdown("""
    <div style='text-align: center; padding: 30px 0;'>
        <h3>📊 Sales Prediction ML Dashboard</h3>
        <p><em>Built with ❤️ using Streamlit and Machine Learning</em></p>
        <p><strong>Make data-driven decisions for your advertising strategy</strong></p>
        <p style='font-size: 0.9em; color: #999;'>Version 1.0 | Last Updated: 2026 | For Educational & Business Use</p>
    </div>
    """, unsafe_allow_html=True)
