"""
Data Generation Page
Generate synthetic bank transaction data for training.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.data_generator import TransactionGenerator, save_dataset
from src.utils import (
    init_session_state, ensure_directories, get_dataset_path,
    DATA_DIR, create_sidebar_info
)

# Page config
st.set_page_config(
    page_title="Data Generation | Fraud Detection",
    page_icon="📊",
    layout="wide"
)

# Initialize
ensure_directories()
init_session_state()

# Page header
st.title("📊 Data Generation")
st.markdown("Generate synthetic bank transaction data for ML training")
st.markdown("---")

# Configuration section
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### ⚙️ Configuration")
    
    n_transactions = st.slider(
        "Number of Transactions",
        min_value=100,
        max_value=10000,
        value=1000,
        step=100,
        help="Total number of transactions to generate"
    )
    
    fraud_ratio = st.slider(
        "Fraud Ratio (%)",
        min_value=1,
        max_value=30,
        value=10,
        help="Percentage of fraudulent transactions"
    ) / 100
    
    random_seed = st.number_input(
        "Random Seed",
        min_value=1,
        max_value=9999,
        value=42,
        help="Seed for reproducibility"
    )
    
    st.markdown("---")
    
    # Generate button
    if st.button("🚀 Generate Dataset", type="primary", use_container_width=True):
        with st.spinner("Generating transactions..."):
            generator = TransactionGenerator(seed=random_seed)
            df = generator.generate_dataset(
                n_transactions=n_transactions,
                fraud_ratio=fraud_ratio
            )
            
            # Store in session state
            st.session_state.dataset = df
            
            # Save to file
            save_dataset(df, get_dataset_path())
            
            st.success(f"✅ Generated {len(df)} transactions!")
            st.balloons()

with col2:
    st.markdown("### 📈 Dataset Preview")
    
    if st.session_state.dataset is not None:
        df = st.session_state.dataset
        
        # Summary metrics
        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Total Transactions", f"{len(df):,}")
        with metric_cols[1]:
            fraud_count = df['is_fraud'].sum()
            st.metric("Fraudulent", f"{fraud_count:,}")
        with metric_cols[2]:
            st.metric("Normal", f"{len(df) - fraud_count:,}")
        with metric_cols[3]:
            st.metric("Fraud Rate", f"{(fraud_count/len(df)):.1%}")
        
        # Data preview
        st.markdown("#### Sample Data")
        display_cols = ['timestamp', 'amount', 'merchant_category', 'hour', 
                       'distance_from_home', 'is_fraud']
        st.dataframe(
            df[display_cols].head(10),
            use_container_width=True,
            hide_index=True
        )
        
    else:
        st.info("👆 Configure parameters and click 'Generate Dataset' to create synthetic data.")

st.markdown("---")

# Visualizations
if st.session_state.dataset is not None:
    df = st.session_state.dataset
    
    st.markdown("### 📊 Data Visualizations")
    
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        # Amount distribution by fraud status
        fig1 = px.histogram(
            df, 
            x='amount', 
            color='is_fraud',
            barmode='overlay',
            title="Transaction Amount Distribution",
            labels={'is_fraud': 'Fraud Status', 'amount': 'Amount ($)'},
            color_discrete_map={0: '#00CC96', 1: '#EF553B'},
            opacity=0.7
        )
        fig1.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        fig1.for_each_trace(
            lambda t: t.update(name='Fraudulent' if t.name == '1' else 'Normal')
        )
        st.plotly_chart(fig1, use_container_width=True)
        
        # Transactions by hour
        hourly = df.groupby(['hour', 'is_fraud']).size().reset_index(name='count')
        fig3 = px.bar(
            hourly,
            x='hour',
            y='count',
            color='is_fraud',
            title="Transactions by Hour of Day",
            labels={'hour': 'Hour', 'count': 'Count'},
            color_discrete_map={0: '#00CC96', 1: '#EF553B'},
            barmode='stack'
        )
        fig3.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        fig3.for_each_trace(
            lambda t: t.update(name='Fraudulent' if t.name == '1' else 'Normal')
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    with viz_col2:
        # Distance distribution
        fig2 = px.box(
            df,
            x='is_fraud',
            y='distance_from_home',
            color='is_fraud',
            title="Distance from Home by Fraud Status",
            labels={'is_fraud': 'Fraud Status', 'distance_from_home': 'Distance (km)'},
            color_discrete_map={0: '#00CC96', 1: '#EF553B'}
        )
        fig2.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False
        )
        fig2.update_xaxes(tickvals=[0, 1], ticktext=['Normal', 'Fraudulent'])
        st.plotly_chart(fig2, use_container_width=True)
        
        # Merchant category distribution
        cat_fraud = df.groupby(['merchant_category', 'is_fraud']).size().reset_index(name='count')
        fig4 = px.bar(
            cat_fraud,
            x='merchant_category',
            y='count',
            color='is_fraud',
            title="Transactions by Merchant Category",
            labels={'merchant_category': 'Category', 'count': 'Count'},
            color_discrete_map={0: '#00CC96', 1: '#EF553B'},
            barmode='group'
        )
        fig4.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis_tickangle=-45
        )
        fig4.for_each_trace(
            lambda t: t.update(name='Fraudulent' if t.name == '1' else 'Normal')
        )
        st.plotly_chart(fig4, use_container_width=True)
    
    st.markdown("---")
    
    # Download section
    st.markdown("### 💾 Export Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="fraud_transactions.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        st.info(f"📁 Dataset saved to: `{get_dataset_path()}`")
    
    with col3:
        if st.button("➡️ Proceed to Training", use_container_width=True):
            st.switch_page("pages/2_🧠_Model_Training.py")

# Sidebar
create_sidebar_info()
