"""
Machine Learning Model Module for Fraud Detection
Uses Logistic Regression for supervised classification.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any, Optional


class FraudDetectionModel:
    """Logistic Regression-based fraud detection model."""
    
    # Features used for training
    FEATURE_COLUMNS = [
        'amount',
        'hour',
        'day_of_week',
        'distance_from_home',
        'is_weekend',
        'is_night',
        'amount_zscore',
        'log_amount',
        'merchant_category_encoded',
        'distance_category_encoded'
    ]
    
    TARGET_COLUMN = 'is_fraud'
    
    def __init__(self):
        """Initialize the model."""
        self.model: Optional[LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_trained: bool = False
        self.metrics: Dict[str, Any] = {}
        self.feature_importance: Dict[str, float] = {}
        
    def prepare_data(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training.
        
        Args:
            df: DataFrame with transaction data
            test_size: Proportion of data for testing
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Select features
        X = df[self.FEATURE_COLUMNS].copy()
        y = df[self.TARGET_COLUMN].copy()
        
        # Handle missing values
        X = X.fillna(0)
        
        # Split data with stratification to maintain fraud ratio
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=42,
            stratify=y
        )
        
        # Initialize and fit scaler
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values
    
    def train(
        self, 
        df: pd.DataFrame,
        test_size: float = 0.2,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str = 'balanced'
    ) -> Dict[str, Any]:
        """
        Train the Logistic Regression model.
        
        Args:
            df: DataFrame with training data
            test_size: Proportion for testing
            C: Regularization strength (lower = more regularization)
            max_iter: Maximum iterations for optimization
            class_weight: 'balanced' to handle imbalanced data
            
        Returns:
            Dictionary with training metrics
        """
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(df, test_size)
        
        # Initialize model with hyperparameters
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            solver='lbfgs',
            random_state=42
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Calculate ROC curve points
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        self.metrics['roc_curve'] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist()
        }
        
        # Feature importance (coefficients)
        self.feature_importance = dict(zip(
            self.FEATURE_COLUMNS,
            self.model.coef_[0].tolist()
        ))
        
        return self.metrics
    
    def predict(self, transaction: dict) -> Tuple[int, float]:
        """
        Predict if a single transaction is fraudulent.
        
        Args:
            transaction: Dictionary with transaction features
            
        Returns:
            Tuple of (prediction, probability)
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet!")
        
        # Extract features
        features = []
        for col in self.FEATURE_COLUMNS:
            value = transaction.get(col, 0)
            if pd.isna(value):
                value = 0
            features.append(value)
        
        # Scale features
        features_scaled = self.scaler.transform([features])
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0][1]
        
        return int(prediction), float(probability)
    
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict fraud for a batch of transactions.
        
        Args:
            df: DataFrame with transactions
            
        Returns:
            DataFrame with predictions added
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet!")
        
        X = df[self.FEATURE_COLUMNS].copy().fillna(0)
        X_scaled = self.scaler.transform(X)
        
        df = df.copy()
        df['prediction'] = self.model.predict(X_scaled)
        df['fraud_probability'] = self.model.predict_proba(X_scaled)[:, 1]
        
        return df
    
    def get_anomaly_reasons(self, transaction: dict, probability: float) -> list:
        """
        Identify reasons why a transaction might be fraudulent.
        
        Args:
            transaction: Transaction data
            probability: Fraud probability
            
        Returns:
            List of anomaly reasons
        """
        reasons = []
        
        # High amount
        if transaction.get('amount', 0) > 1000:
            reasons.append(f"Unusually high transaction amount: ${transaction['amount']:.2f}")
        
        if transaction.get('amount_zscore', 0) > 2:
            reasons.append("Transaction amount significantly above your average")
        
        # Night transaction
        hour = transaction.get('hour', 12)
        if hour < 6 or hour >= 23:
            reasons.append(f"Transaction at unusual time: {hour}:00")
        
        # Far from home
        distance = transaction.get('distance_from_home', 0)
        if distance > 100:
            reasons.append(f"Transaction {distance:.0f}km from your usual location")
        
        # High probability
        if probability > 0.8:
            reasons.append("Multiple fraud indicators detected")
        elif probability > 0.6:
            reasons.append("Transaction pattern differs from your history")
        
        return reasons if reasons else ["Unusual transaction pattern detected"]
    
    def save(self, filepath: str) -> None:
        """Save the trained model to disk."""
        if not self.is_trained:
            raise ValueError("Model has not been trained yet!")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'metrics': self.metrics,
            'feature_importance': self.feature_importance,
            'feature_columns': self.FEATURE_COLUMNS
        }
        
        joblib.dump(model_data, filepath)
    
    def load(self, filepath: str) -> None:
        """Load a trained model from disk."""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.metrics = model_data.get('metrics', {})
        self.feature_importance = model_data.get('feature_importance', {})
        self.is_trained = True
    
    def get_metrics_summary(self) -> str:
        """Get a formatted summary of model metrics."""
        if not self.metrics:
            return "No metrics available. Train the model first."
        
        summary = f"""
Model Performance Metrics:
==========================
Accuracy:  {self.metrics['accuracy']:.2%}
Precision: {self.metrics['precision']:.2%}
Recall:    {self.metrics['recall']:.2%}
F1 Score:  {self.metrics['f1']:.2%}
ROC AUC:   {self.metrics['roc_auc']:.2%}

Confusion Matrix:
{np.array(self.metrics['confusion_matrix'])}
"""
        return summary
