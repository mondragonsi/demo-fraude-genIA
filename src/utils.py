"""
Utility functions and shared components for the Fraud Detection System.
"""

import streamlit as st
from pathlib import Path
from typing import Optional
import os


# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_directories():
    """Ensure required directories exist."""
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)


def get_openai_api_key() -> Optional[str]:
    """Get OpenAI API key from session state or environment."""
    # Check session state first
    if 'openai_api_key' in st.session_state and st.session_state.openai_api_key:
        return st.session_state.openai_api_key
    
    # Check environment variable
    env_key = os.environ.get('OPENAI_API_KEY')
    if env_key:
        return env_key
    
    return None


def set_openai_api_key(api_key: str) -> None:
    """Store OpenAI API key in session state."""
    st.session_state.openai_api_key = api_key


def get_model_path() -> Path:
    """Get path to the saved model."""
    return MODELS_DIR / "fraud_model.joblib"


def get_dataset_path() -> Path:
    """Get path to the generated dataset."""
    return DATA_DIR / "transactions.csv"


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'dataset': None,
        'model_trained': False,
        'model': None,
        'openai_api_key': None,
        'simulation_history': [],
        'fraud_alerts': [],
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def format_currency(amount: float) -> str:
    """Format amount as currency."""
    return f"${amount:,.2f}"


def format_percentage(value: float) -> str:
    """Format value as percentage."""
    return f"{value:.1%}"


def get_risk_color(probability: float) -> str:
    """Get color based on risk probability."""
    if probability >= 0.8:
        return "#FF4B4B"  # Red
    elif probability >= 0.5:
        return "#FFA500"  # Orange
    elif probability >= 0.3:
        return "#FFD700"  # Yellow
    else:
        return "#00CC00"  # Green


def get_risk_label(probability: float) -> str:
    """Get risk label based on probability."""
    if probability >= 0.8:
        return "🚨 High Risk"
    elif probability >= 0.5:
        return "⚠️ Medium Risk"
    elif probability >= 0.3:
        return "⚡ Low Risk"
    else:
        return "✅ Normal"


def display_metric_card(label: str, value: str, delta: str = None):
    """Display a styled metric card."""
    st.metric(label=label, value=value, delta=delta)


def create_sidebar_info():
    """Create informational sidebar content."""
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📖 About")
        st.markdown("""
        This system demonstrates AI-powered 
        fraud detection using:
        
        - 🧠 **Logistic Regression** for ML
        - 🤖 **OpenAI GPT** for alerts
        - 📊 **Real-time simulation**
        """)
        
        st.markdown("---")
        st.markdown("### 🔗 Quick Links")
        
        if st.button("📊 Generate Data", use_container_width=True):
            st.switch_page("pages/1_📊_Data_Generation.py")
        
        if st.button("🧠 Train Model", use_container_width=True):
            st.switch_page("pages/2_🧠_Model_Training.py")
        
        if st.button("🎮 Run Simulation", use_container_width=True):
            st.switch_page("pages/3_🎮_Fraud_Simulation.py")
