"""
Settings Page
Configure OpenAI API key and application preferences.
"""

import streamlit as st
from src.utils import (
    init_session_state, ensure_directories, get_openai_api_key,
    set_openai_api_key, get_model_path, get_dataset_path, create_sidebar_info
)
from src.genai_alerts import FraudAlertGenerator
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Settings | Fraud Detection",
    page_icon="⚙️",
    layout="wide"
)

# Initialize
ensure_directories()
init_session_state()

# Page header
st.title("⚙️ Settings")
st.markdown("Configure your Fraud Detection System")
st.markdown("---")

# OpenAI API Configuration
st.markdown("### 🔑 OpenAI API Configuration")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    The OpenAI API key is loaded from your `.env` file.
    
    **To configure:** Edit the `.env` file in the project root and add your key:
    ```
    OPENAI_API_KEY=sk-your-key-here
    ```
    
    **Get your API key:** [OpenAI Platform](https://platform.openai.com/api-keys)
    """)
    
    current_key = get_openai_api_key()
    if current_key:
        masked_key = f"{current_key[:8]}...{current_key[-4:]}"
        st.success(f"✅ **API Key Configured:** {masked_key}")
    else:
        st.warning("⚠️ **API Key Not Found** - Please add it to your `.env` file")
    
    if st.button("🧪 Test Connection", type="primary", use_container_width=True):
        key = get_openai_api_key()
        if key:
            with st.spinner("Testing connection..."):
                try:
                    alert_gen = FraudAlertGenerator(key)
                    # Quick test
                    test_trans = {
                        'amount': 100,
                        'hour': 12,
                        'minute': 30,
                        'merchant_category': 'grocery',
                        'distance_from_home': 5,
                        'day_of_week': 2
                    }
                    result = alert_gen.generate_alert(test_trans, 0.5, ["Test"])
                    if "error" not in result.lower():
                        st.success("✅ Connection successful! OpenAI API is working.")
                    else:
                        st.error(f"❌ API Error: {result}")
                except Exception as e:
                    st.error(f"❌ Connection failed: {str(e)}")
        else:
            st.warning("⚠️ Please configure an API key in your `.env` file first")

with col2:
    st.markdown("#### ℹ️ API Key Info")
    st.markdown("""
    Your API key enables:
    
    - 🤖 AI-generated fraud alerts
    - 📝 Natural language explanations
    - 🎯 Context-aware recommendations
    
    **Without API key:**
    - Template-based alerts work
    - Basic functionality available
    
    **Pricing:**
    - Pay per use (~$0.002/alert)
    - GPT-3.5-turbo is cost-effective
    """)

st.markdown("---")

# Model Configuration
st.markdown("### 🧠 Model Configuration")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Saved Model")
    
    model_path = get_model_path()
    if Path(model_path).exists():
        st.success(f"✅ Model available at:\n`{model_path}`")
        
        if st.session_state.model is not None:
            metrics = st.session_state.model.metrics
            if metrics:
                st.markdown(f"""
                **Model Performance:**
                - Accuracy: {metrics.get('accuracy', 0):.1%}
                - F1 Score: {metrics.get('f1', 0):.1%}
                - ROC AUC: {metrics.get('roc_auc', 0):.1%}
                """)
    else:
        st.warning("⚠️ No saved model found")
        if st.button("🧠 Train Model Now"):
            st.switch_page("pages/2_🧠_Model_Training.py")

with col2:
    st.markdown("#### Saved Dataset")
    
    dataset_path = get_dataset_path()
    if Path(dataset_path).exists():
        st.success(f"✅ Dataset available at:\n`{dataset_path}`")
        
        if st.session_state.dataset is not None:
            df = st.session_state.dataset
            st.markdown(f"""
            **Dataset Info:**
            - Transactions: {len(df):,}
            - Fraud Rate: {df['is_fraud'].mean():.1%}
            """)
    else:
        st.warning("⚠️ No saved dataset found")
        if st.button("📊 Generate Data Now"):
            st.switch_page("pages/1_📊_Data_Generation.py")

st.markdown("---")

# Alert Preferences
st.markdown("### 🔔 Alert Preferences")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### OpenAI Model Selection")
    
    model_options = {
        'gpt-3.5-turbo': 'GPT-3.5 Turbo (Fast & Cost-effective)',
        'gpt-4': 'GPT-4 (Most Capable)',
        'gpt-4-turbo': 'GPT-4 Turbo (Fast & Capable)'
    }
    
    selected_model = st.selectbox(
        "Select Model",
        options=list(model_options.keys()),
        format_func=lambda x: model_options[x],
        help="Choose the OpenAI model for generating alerts"
    )
    
    if 'openai_model' not in st.session_state:
        st.session_state.openai_model = 'gpt-3.5-turbo'
    
    if st.button("💾 Save Model Preference"):
        st.session_state.openai_model = selected_model
        st.success(f"✅ Model set to {selected_model}")

with col2:
    st.markdown("#### Detection Threshold")
    
    threshold = st.slider(
        "Fraud Alert Threshold",
        min_value=0.3,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Minimum probability to trigger a fraud alert"
    )
    
    st.markdown(f"""
    **Current Setting:** {threshold:.0%}
    
    - **Lower threshold:** More alerts, fewer missed frauds
    - **Higher threshold:** Fewer false alarms
    """)
    
    if 'fraud_threshold' not in st.session_state:
        st.session_state.fraud_threshold = 0.5
    
    if st.button("💾 Save Threshold"):
        st.session_state.fraud_threshold = threshold
        st.success(f"✅ Threshold set to {threshold:.0%}")

st.markdown("---")

# System Information
st.markdown("### ℹ️ System Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    #### 🐍 Python Packages
    - Streamlit
    - Scikit-learn
    - Pandas & NumPy
    - OpenAI
    - Plotly
    """)

with col2:
    st.markdown("""
    #### 🤖 ML Model
    - Logistic Regression
    - StandardScaler
    - Stratified Split
    - Balanced Classes
    """)

with col3:
    st.markdown("""
    #### 📊 Features Used
    - Transaction Amount
    - Time of Day
    - Distance from Home
    - Merchant Category
    - Statistical Z-scores
    """)

st.markdown("---")

# Reset options
st.markdown("### 🔄 Reset Options")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🗑️ Clear Session State", use_container_width=True):
        for key in ['dataset', 'model', 'model_trained', 'simulation_transactions']:
            if key in st.session_state:
                st.session_state[key] = None if key != 'simulation_transactions' else []
        st.success("✅ Session state cleared")
        st.rerun()

with col2:
    if st.button("🔄 Reload Model", use_container_width=True):
        try:
            from src.ml_model import FraudDetectionModel
            model = FraudDetectionModel()
            model.load(get_model_path())
            st.session_state.model = model
            st.session_state.model_trained = True
            st.success("✅ Model reloaded")
        except Exception as e:
            st.error(f"❌ Failed to load model: {str(e)}")

with col3:
    if st.button("🔄 Reload Dataset", use_container_width=True):
        try:
            from src.data_generator import load_dataset
            df = load_dataset(get_dataset_path())
            st.session_state.dataset = df
            st.success("✅ Dataset reloaded")
        except Exception as e:
            st.error(f"❌ Failed to load dataset: {str(e)}")

# Sidebar
create_sidebar_info()
