"""
Model Training Page
Train Logistic Regression model for fraud detection.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ml_model import FraudDetectionModel
from src.data_generator import load_dataset
from src.utils import (
    init_session_state, ensure_directories, get_dataset_path,
    get_model_path, create_sidebar_info
)

# Page config
st.set_page_config(
    page_title="Model Training | Fraud Detection",
    page_icon="🧠",
    layout="wide"
)

# Initialize
ensure_directories()
init_session_state()

# Page header
st.title("🧠 Model Training")
st.markdown("Train a Logistic Regression model for fraud detection")
st.markdown("---")

# Check for dataset
if st.session_state.dataset is None:
    # Try to load from file
    try:
        df = load_dataset(get_dataset_path())
        st.session_state.dataset = df
    except:
        st.warning("⚠️ No dataset available. Please generate data first.")
        if st.button("📊 Go to Data Generation", use_container_width=True):
            st.switch_page("pages/1_📊_Data_Generation.py")
        st.stop()

df = st.session_state.dataset

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### ⚙️ Training Configuration")
    
    # Dataset info
    st.markdown("#### 📊 Dataset")
    st.info(f"**Transactions:** {len(df):,}\n\n**Fraud Rate:** {df['is_fraud'].mean():.1%}")
    
    st.markdown("---")
    
    # Hyperparameters
    st.markdown("#### 🎛️ Hyperparameters")
    
    test_size = st.slider(
        "Test Split (%)",
        min_value=10,
        max_value=40,
        value=20,
        help="Percentage of data for testing"
    ) / 100
    
    regularization = st.slider(
        "Regularization (C)",
        min_value=0.01,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Lower = more regularization"
    )
    
    max_iter = st.number_input(
        "Max Iterations",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100
    )
    
    class_weight = st.selectbox(
        "Class Weight",
        options=['balanced', 'none'],
        help="Use 'balanced' for imbalanced datasets"
    )
    class_weight = None if class_weight == 'none' else 'balanced'
    
    st.markdown("---")
    
    # Train button
    if st.button("🚀 Train Model", type="primary", use_container_width=True):
        with st.spinner("Training model..."):
            # Initialize model
            model = FraudDetectionModel()
            
            # Train
            metrics = model.train(
                df,
                test_size=test_size,
                C=regularization,
                max_iter=max_iter,
                class_weight=class_weight
            )
            
            # Save model
            model.save(get_model_path())
            
            # Update session state
            st.session_state.model = model
            st.session_state.model_trained = True
            st.session_state.model_metrics = metrics
            st.session_state.feature_importance = model.feature_importance
            
            st.success("✅ Model trained and saved successfully!")
            st.balloons()

with col2:
    st.markdown("### 📈 Training Results")
    
    if st.session_state.model_trained and 'model_metrics' in st.session_state:
        metrics = st.session_state.model_metrics
        
        # Key metrics
        metric_cols = st.columns(5)
        with metric_cols[0]:
            st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        with metric_cols[1]:
            st.metric("Precision", f"{metrics['precision']:.1%}")
        with metric_cols[2]:
            st.metric("Recall", f"{metrics['recall']:.1%}")
        with metric_cols[3]:
            st.metric("F1 Score", f"{metrics['f1']:.1%}")
        with metric_cols[4]:
            st.metric("ROC AUC", f"{metrics['roc_auc']:.1%}")
        
        st.markdown("---")
        
        # Visualizations
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # Confusion Matrix
            st.markdown("#### Confusion Matrix")
            cm = np.array(metrics['confusion_matrix'])
            
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted Normal', 'Predicted Fraud'],
                y=['Actual Normal', 'Actual Fraud'],
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 20},
                colorscale='Blues',
                showscale=False
            ))
            fig_cm.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=350
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Interpretation
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"""
            **Interpretation:**
            - ✅ True Negatives (Normal correctly identified): **{tn}**
            - ✅ True Positives (Fraud correctly caught): **{tp}**
            - ⚠️ False Positives (False alarms): **{fp}**
            - ❌ False Negatives (Missed fraud): **{fn}**
            """)
        
        with viz_col2:
            # ROC Curve
            st.markdown("#### ROC Curve")
            roc = metrics['roc_curve']
            
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=roc['fpr'],
                y=roc['tpr'],
                mode='lines',
                name=f"Model (AUC = {metrics['roc_auc']:.3f})",
                line=dict(color='#00CC96', width=3)
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random Guess',
                line=dict(color='gray', dash='dash')
            ))
            fig_roc.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=350,
                legend=dict(x=0.6, y=0.1)
            )
            st.plotly_chart(fig_roc, use_container_width=True)
            
            st.info("""
            **ROC AUC Score** measures how well the model distinguishes 
            between fraud and normal transactions. 
            - 1.0 = Perfect
            - 0.5 = Random guess
            """)
        
        st.markdown("---")
        
        # Feature importance
        if 'feature_importance' in st.session_state:
            st.markdown("#### 🔍 Feature Importance")
            
            importance = st.session_state.feature_importance
            importance_df = pd.DataFrame({
                'Feature': list(importance.keys()),
                'Coefficient': list(importance.values())
            })
            importance_df['Abs_Coef'] = importance_df['Coefficient'].abs()
            importance_df = importance_df.sort_values('Abs_Coef', ascending=True)
            
            fig_imp = px.bar(
                importance_df,
                x='Coefficient',
                y='Feature',
                orientation='h',
                title="Logistic Regression Coefficients",
                color='Coefficient',
                color_continuous_scale=['#EF553B', '#FFFFFF', '#00CC96'],
                color_continuous_midpoint=0
            )
            fig_imp.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                showlegend=False,
                height=400
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            
            st.markdown("""
            **Positive coefficients** → Increase fraud probability  
            **Negative coefficients** → Decrease fraud probability
            """)
        
        st.markdown("---")
        
        # Decision Boundary Visualization
        st.markdown("#### 🗺️ Decision Boundary Visualization")
        st.markdown("*Visualizing how the model separates fraud from normal transactions using the 2 most important features*")
        
        if st.session_state.model is not None and 'feature_importance' in st.session_state:
            try:
                # Get the two most important features
                importance = st.session_state.feature_importance
                importance_sorted = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)
                top_features = [feat for feat, _ in importance_sorted[:2]]
                
                # Prepare data for visualization
                model = st.session_state.model
                X = df[FraudDetectionModel.FEATURE_COLUMNS].copy()
                y = df['is_fraud']
                
                # Scale features using model's scaler
                X_scaled = model.scaler.transform(X)
                X_scaled_df = pd.DataFrame(X_scaled, columns=FraudDetectionModel.FEATURE_COLUMNS)
                
                # Get indices of top 2 features
                feat1_idx = FraudDetectionModel.FEATURE_COLUMNS.index(top_features[0])
                feat2_idx = FraudDetectionModel.FEATURE_COLUMNS.index(top_features[1])
                
                # Create meshgrid for decision boundary
                x_min, x_max = X_scaled_df[top_features[0]].min() - 0.5, X_scaled_df[top_features[0]].max() + 0.5
                y_min, y_max = X_scaled_df[top_features[1]].min() - 0.5, X_scaled_df[top_features[1]].max() + 0.5
                
                xx, yy = np.meshgrid(
                    np.linspace(x_min, x_max, 100),
                    np.linspace(y_min, y_max, 100)
                )
                
                # Create input for prediction (use mean values for other features)
                mean_features = X_scaled_df.mean().values
                grid_points = np.tile(mean_features, (xx.ravel().shape[0], 1))
                grid_points[:, feat1_idx] = xx.ravel()
                grid_points[:, feat2_idx] = yy.ravel()
                
                # Get predictions
                Z = model.model.predict_proba(grid_points)[:, 1]
                Z = Z.reshape(xx.shape)
                
                # Create the plot
                fig_boundary = go.Figure()
                
                # Add contour for decision boundary
                fig_boundary.add_trace(go.Contour(
                    x=np.linspace(x_min, x_max, 100),
                    y=np.linspace(y_min, y_max, 100),
                    z=Z,
                    colorscale=[[0, 'rgba(0, 204, 150, 0.3)'], [0.5, 'rgba(255, 255, 255, 0.1)'], [1, 'rgba(239, 85, 59, 0.3)']],
                    contours=dict(
                        showlines=True,
                        start=0.5,
                        end=0.5,
                        size=0.1
                    ),
                    showscale=True,
                    colorbar=dict(title="Fraud<br>Probability", tickformat=".0%"),
                    hovertemplate="Fraud Probability: %{z:.1%}<extra></extra>"
                ))
                
                # Sample points for visualization (to avoid overcrowding)
                sample_size = min(500, len(df))
                sample_idx = np.random.choice(len(df), sample_size, replace=False)
                
                # Add normal transactions
                normal_mask = y.iloc[sample_idx] == 0
                fig_boundary.add_trace(go.Scatter(
                    x=X_scaled_df[top_features[0]].iloc[sample_idx][normal_mask],
                    y=X_scaled_df[top_features[1]].iloc[sample_idx][normal_mask],
                    mode='markers',
                    marker=dict(color='#00CC96', size=6, opacity=0.6, line=dict(width=1, color='white')),
                    name='Normal',
                    hovertemplate=f"{top_features[0]}: %{{x:.2f}}<br>{top_features[1]}: %{{y:.2f}}<extra>Normal</extra>"
                ))
                
                # Add fraud transactions
                fraud_mask = y.iloc[sample_idx] == 1
                fig_boundary.add_trace(go.Scatter(
                    x=X_scaled_df[top_features[0]].iloc[sample_idx][fraud_mask],
                    y=X_scaled_df[top_features[1]].iloc[sample_idx][fraud_mask],
                    mode='markers',
                    marker=dict(color='#EF553B', size=8, opacity=0.8, symbol='x', line=dict(width=1, color='white')),
                    name='Fraud',
                    hovertemplate=f"{top_features[0]}: %{{x:.2f}}<br>{top_features[1]}: %{{y:.2f}}<extra>Fraud</extra>"
                ))
                
                fig_boundary.update_layout(
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    xaxis_title=f"{top_features[0]} (scaled)",
                    yaxis_title=f"{top_features[1]} (scaled)",
                    title=f"Decision Boundary: {top_features[0]} vs {top_features[1]}",
                    height=500,
                    legend=dict(x=0.02, y=0.98, bgcolor='rgba(0,0,0,0.5)')
                )
                
                st.plotly_chart(fig_boundary, use_container_width=True)
                
                st.markdown(f"""
                **How to read this chart:**
                - 🟢 **Green points**: Normal transactions
                - 🔴 **Red X marks**: Fraudulent transactions  
                - **White line**: Decision boundary (50% probability threshold)
                - **Background color**: Probability gradient (green = low fraud risk, red = high fraud risk)
                
                The model uses **{top_features[0]}** and **{top_features[1]}** as the two most influential features.
                Points on the red side of the boundary are classified as fraud.
                """)
                
            except Exception as e:
                st.warning(f"Could not generate decision boundary visualization: {str(e)}")
        
        st.markdown("---")
        
        # Next steps
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"📁 Model saved to: `{get_model_path()}`")
        with col2:
            if st.button("🎮 Start Fraud Simulation", use_container_width=True):
                st.switch_page("pages/3_🎮_Fraud_Simulation.py")
    
    else:
        st.info("👈 Configure parameters and click 'Train Model' to see results.")
        
        # Show what features will be used
        st.markdown("#### 📋 Features Used for Training")
        
        features = FraudDetectionModel.FEATURE_COLUMNS
        feature_desc = {
            'amount': 'Transaction amount in dollars',
            'hour': 'Hour of the day (0-23)',
            'day_of_week': 'Day of week (0=Mon, 6=Sun)',
            'distance_from_home': 'Distance from usual location (km)',
            'is_weekend': 'Weekend indicator (0/1)',
            'is_night': 'Night time indicator (0/1)',
            'amount_zscore': 'Amount deviation from average',
            'log_amount': 'Log-transformed amount',
            'merchant_category_encoded': 'Merchant type code',
            'distance_category_encoded': 'Distance category code'
        }
        
        for feat in features:
            st.markdown(f"- **{feat}**: {feature_desc.get(feat, '')}")

# Sidebar
create_sidebar_info()
