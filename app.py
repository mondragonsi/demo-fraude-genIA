"""
Fraud Detection System with GenAI
Main Streamlit Application Entry Point

A comprehensive fraud detection simulation system using:
- Scikit-learn Logistic Regression for ML
- OpenAI API for user-friendly fraud alerts
"""

import streamlit as st
from src.utils import init_session_state, ensure_directories, create_sidebar_info

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize
ensure_directories()
init_session_state()

# Custom CSS for premium design
st.markdown("""
<style>
    /* Main theme */
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Cards */
    .stMetric {
        background: linear-gradient(135deg, #0f3460 0%, #1a1a2e 100%);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(90deg, #00d9ff, #00ff88);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 25px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Alert boxes */
    .fraud-alert {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        margin: 10px 0;
    }
    
    .safe-alert {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        margin: 10px 0;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f3460 100%);
    }
    
    /* Feature cards */
    .feature-card {
        background: rgba(255,255,255,0.05);
        padding: 25px;
        border-radius: 15px;
        border: 1px solid rgba(255,255,255,0.1);
        margin: 10px 0;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        border-color: rgba(0,217,255,0.5);
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

# Main content
st.title("🔒 AI Fraud Detection System")
st.markdown("### Powered by Machine Learning & Generative AI")

st.markdown("---")

# Introduction
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    Welcome to the **AI-Powered Fraud Detection System**! This demonstration 
    showcases how modern machine learning and generative AI can work together 
    to protect your financial transactions.
    
    #### 🎯 What This System Does:
    
    1. **📊 Generate Data** - Create realistic synthetic bank transactions
    2. **🧠 Train Model** - Use Logistic Regression to learn fraud patterns  
    3. **🎮 Simulate** - Run real-time fraud detection with AI-powered alerts
    """)

with col2:
    # Status indicators
    st.markdown("#### 📈 System Status")
    
    dataset_status = "✅ Ready" if st.session_state.dataset is not None else "⏳ Not Generated"
    model_status = "✅ Trained" if st.session_state.model_trained else "⏳ Not Trained"
    api_status = "✅ Configured" if st.session_state.openai_api_key else "⏳ Not Set"
    
    st.info(f"**Dataset:** {dataset_status}")
    st.info(f"**ML Model:** {model_status}")
    st.info(f"**OpenAI API:** {api_status}")

st.markdown("---")

# Feature cards
st.markdown("### 🚀 Get Started")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h4>📊 Data Generation</h4>
        <p>Create synthetic transaction data with configurable fraud ratios</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Generate Data →", key="btn_data", use_container_width=True):
        st.switch_page("pages/1_📊_Data_Generation.py")

with col2:
    st.markdown("""
    <div class="feature-card">
        <h4>🧠 Model Training</h4>
        <p>Train Logistic Regression model with scikit-learn</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Train Model →", key="btn_train", use_container_width=True):
        st.switch_page("pages/2_🧠_Model_Training.py")

with col3:
    st.markdown("""
    <div class="feature-card">
        <h4>🎮 Fraud Simulation</h4>
        <p>Test real-time detection with fraud injection</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Start Simulation →", key="btn_sim", use_container_width=True):
        st.switch_page("pages/3_🎮_Fraud_Simulation.py")

with col4:
    st.markdown("""
    <div class="feature-card">
        <h4>⚙️ Settings</h4>
        <p>Configure OpenAI API key and preferences</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Settings →", key="btn_settings", use_container_width=True):
        st.switch_page("pages/4_⚙️_Settings.py")

st.markdown("---")

# Technology stack
st.markdown("### 🛠️ Technology Stack")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    #### Machine Learning
    - **Scikit-learn** for model training
    - **Logistic Regression** classifier
    - **StandardScaler** for feature normalization
    - Stratified train/test split
    """)

with col2:
    st.markdown("""
    #### Data Processing
    - **Pandas** for data manipulation
    - **NumPy** for numerical operations
    - Synthetic data generation
    - Feature engineering
    """)

with col3:
    st.markdown("""
    #### Generative AI
    - **OpenAI GPT** integration
    - Context-aware alert generation
    - Cognitive ergonomic design
    - User-friendly messaging
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🔒 Fraud Detection System Demo | Built with Streamlit, Scikit-learn & OpenAI</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
create_sidebar_info()
