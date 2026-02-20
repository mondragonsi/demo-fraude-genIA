"""
Fraud Simulation Page
Real-time transaction simulation with fraud detection and GenAI alerts.
"""

import streamlit as st
import pandas as pd
import time
from datetime import datetime
import plotly.graph_objects as go
from src.data_generator import TransactionGenerator
from src.ml_model import FraudDetectionModel
from src.genai_alerts import FraudAlertGenerator
from src.utils import (
    init_session_state, ensure_directories, get_model_path,
    get_openai_api_key, get_risk_color, get_risk_label, create_sidebar_info
)

# Page config
st.set_page_config(
    page_title="Fraud Simulation | Fraud Detection",
    page_icon="🎮",
    layout="wide"
)

# Initialize
ensure_directories()
init_session_state()

# Initialize transaction history in session state
if 'simulation_transactions' not in st.session_state:
    st.session_state.simulation_transactions = []
if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False

# Page header
st.title("🎮 Fraud Detection Simulation")
st.markdown("Real-time transaction monitoring with AI-powered fraud detection")
st.markdown("---")

# Check for trained model
model = None
if st.session_state.model is not None:
    model = st.session_state.model
else:
    # Try to load from file
    try:
        model = FraudDetectionModel()
        model.load(get_model_path())
        st.session_state.model = model
        st.session_state.model_trained = True
    except:
        st.error("⚠️ No trained model available. Please train a model first.")
        if st.button("🧠 Go to Model Training", use_container_width=True):
            st.switch_page("pages/2_🧠_Model_Training.py")
        st.stop()

# Initialize components
generator = TransactionGenerator(seed=int(time.time()))
alert_generator = FraudAlertGenerator(get_openai_api_key())

# Layout
col_left, col_right = st.columns([2, 1])

with col_left:
    st.markdown("### 📡 Transaction Monitor")
    
    # Control buttons
    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)
    
    with btn_col1:
        if st.button("▶️ Generate Normal", type="secondary", use_container_width=True):
            transaction = generator.generate_single_transaction(is_fraud=False)
            prediction, probability = model.predict(transaction)
            transaction['prediction'] = prediction
            transaction['fraud_probability'] = probability
            transaction['generated_time'] = datetime.now().strftime("%H:%M:%S")
            st.session_state.simulation_transactions.insert(0, transaction)
            # Keep only last 20 transactions
            st.session_state.simulation_transactions = st.session_state.simulation_transactions[:20]
    
    with btn_col2:
        if st.button("🚨 INJECT FRAUD", type="primary", use_container_width=True):
            transaction = generator.generate_single_transaction(is_fraud=True)
            prediction, probability = model.predict(transaction)
            transaction['prediction'] = prediction
            transaction['fraud_probability'] = probability
            transaction['generated_time'] = datetime.now().strftime("%H:%M:%S")
            
            # Generate GenAI alert
            reasons = model.get_anomaly_reasons(transaction, probability)
            transaction['anomaly_reasons'] = reasons
            
            # Generate alert message
            alert_message = alert_generator.generate_alert(
                transaction, 
                probability, 
                reasons
            )
            transaction['alert_message'] = alert_message
            
            st.session_state.simulation_transactions.insert(0, transaction)
            st.session_state.simulation_transactions = st.session_state.simulation_transactions[:20]
    
    with btn_col3:
        if st.button("🔄 Generate 5 Normal", use_container_width=True):
            for _ in range(5):
                transaction = generator.generate_single_transaction(is_fraud=False)
                prediction, probability = model.predict(transaction)
                transaction['prediction'] = prediction
                transaction['fraud_probability'] = probability
                transaction['generated_time'] = datetime.now().strftime("%H:%M:%S")
                st.session_state.simulation_transactions.insert(0, transaction)
            st.session_state.simulation_transactions = st.session_state.simulation_transactions[:20]
    
    with btn_col4:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.simulation_transactions = []
    
    st.markdown("---")
    
    # Transaction display
    if st.session_state.simulation_transactions:
        for i, trans in enumerate(st.session_state.simulation_transactions):
            is_fraud_detected = trans.get('prediction', 0) == 1
            probability = trans.get('fraud_probability', 0)
            
            # Card styling based on fraud detection
            if is_fraud_detected:
                card_style = "border-left: 4px solid #ff4b4b; background: linear-gradient(90deg, rgba(255,75,75,0.1) 0%, transparent 100%);"
                icon = "🚨"
            else:
                card_style = "border-left: 4px solid #00cc96; background: linear-gradient(90deg, rgba(0,204,150,0.1) 0%, transparent 100%);"
                icon = "✅"
            
            with st.container():
                st.markdown(f"""
                <div style="padding: 15px; margin: 5px 0; border-radius: 8px; {card_style}">
                """, unsafe_allow_html=True)
                
                cols = st.columns([0.5, 1, 1, 1, 1, 1])
                
                with cols[0]:
                    st.markdown(f"### {icon}")
                
                with cols[1]:
                    st.markdown(f"**${trans['amount']:.2f}**")
                    st.caption(trans['merchant_category'])
                
                with cols[2]:
                    st.markdown(f"**{trans['hour']:02d}:{trans.get('minute', 0):02d}**")
                    st.caption(f"{trans['distance_from_home']:.1f}km away")
                
                with cols[3]:
                    risk_label = get_risk_label(probability)
                    st.markdown(f"**{risk_label}**")
                    st.caption(f"{probability:.1%} fraud prob.")
                
                with cols[4]:
                    st.markdown(f"**{trans.get('generated_time', 'N/A')}**")
                    actual = "Fraud" if trans.get('is_fraud', 0) else "Normal"
                    st.caption(f"Actual: {actual}")
                
                with cols[5]:
                    if is_fraud_detected and 'alert_message' in trans:
                        with st.expander("📢 View Alert"):
                            st.markdown(trans['alert_message'])
                
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("👆 Click 'Generate Normal' to simulate transactions or 'INJECT FRAUD' to test fraud detection.")

with col_right:
    st.markdown("### 📊 Statistics")
    
    if st.session_state.simulation_transactions:
        transactions = st.session_state.simulation_transactions
        
        total = len(transactions)
        detected_fraud = sum(1 for t in transactions if t.get('prediction') == 1)
        actual_fraud = sum(1 for t in transactions if t.get('is_fraud') == 1)
        
        # Metrics
        st.metric("Total Transactions", total)
        st.metric("Fraud Detected", detected_fraud, 
                 delta=f"{detected_fraud/total:.0%}" if total > 0 else "0%")
        st.metric("Actual Fraud Injected", actual_fraud)
        
        # Accuracy on this session
        if actual_fraud > 0:
            true_positives = sum(1 for t in transactions 
                               if t.get('prediction') == 1 and t.get('is_fraud') == 1)
            detection_rate = true_positives / actual_fraud
            st.metric("Detection Rate", f"{detection_rate:.0%}")
        
        st.markdown("---")
        
        # Distribution gauge
        st.markdown("#### Risk Distribution")
        
        probs = [t.get('fraud_probability', 0) for t in transactions]
        avg_prob = sum(probs) / len(probs) if probs else 0
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=avg_prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100], 'ticksuffix': '%'},
                'bar': {'color': get_risk_color(avg_prob)},
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(0,204,150,0.3)'},
                    {'range': [30, 60], 'color': 'rgba(255,165,0,0.3)'},
                    {'range': [60, 100], 'color': 'rgba(255,75,75,0.3)'}
                ],
                'threshold': {
                    'line': {'color': 'white', 'width': 2},
                    'thickness': 0.75,
                    'value': 50
                }
            },
            title={'text': "Avg Risk Score"}
        ))
        fig.update_layout(
            height=250,
            paper_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("Start simulation to see statistics")
    
    st.markdown("---")
    
    # API Status
    st.markdown("#### 🤖 GenAI Status")
    if alert_generator.is_configured():
        st.success("✅ OpenAI API Connected")
        st.caption("AI-powered alerts are enabled")
    else:
        st.warning("⚠️ OpenAI API Not Configured")
        st.caption("Using template-based alerts")
        if st.button("⚙️ Configure API Key"):
            st.switch_page("pages/4_⚙️_Settings.py")

st.markdown("---")

# Latest fraud alert display
st.markdown("### 🔔 Latest Fraud Alert")

fraud_transactions = [t for t in st.session_state.simulation_transactions 
                     if t.get('prediction') == 1]

if fraud_transactions:
    latest_fraud = fraud_transactions[0]
    
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, rgba(255,75,75,0.2) 0%, rgba(255,100,100,0.1) 100%);
        border: 2px solid #ff4b4b;
        border-radius: 15px;
        padding: 25px;
        margin: 10px 0;
    ">
    """, unsafe_allow_html=True)
    
    if 'alert_message' in latest_fraud:
        st.markdown(latest_fraud['alert_message'])
    else:
        st.markdown(f"""
        **🚨 Suspicious Transaction Detected!**
        
        - Amount: **${latest_fraud['amount']:.2f}**
        - Merchant: {latest_fraud['merchant_category']}
        - Risk Score: **{latest_fraud['fraud_probability']:.1%}**
        """)
    
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("No fraud detected yet. Click 'INJECT FRAUD' to test the detection system.")

# Sidebar
create_sidebar_info()
