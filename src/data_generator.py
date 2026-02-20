"""
Data Generator Module for Fraud Detection System
Generates synthetic bank transaction data with normal and fraudulent patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


class TransactionGenerator:
    """Generates synthetic bank transaction data for fraud detection training."""
    
    # Merchant categories with typical transaction ranges
    MERCHANT_CATEGORIES = {
        'grocery': {'min': 10, 'max': 200, 'weight': 0.25},
        'restaurant': {'min': 15, 'max': 150, 'weight': 0.20},
        'gas_station': {'min': 20, 'max': 100, 'weight': 0.15},
        'online_shopping': {'min': 20, 'max': 500, 'weight': 0.15},
        'entertainment': {'min': 10, 'max': 200, 'weight': 0.10},
        'utilities': {'min': 50, 'max': 300, 'weight': 0.08},
        'travel': {'min': 100, 'max': 2000, 'weight': 0.05},
        'healthcare': {'min': 20, 'max': 500, 'weight': 0.02},
    }
    
    # Fraud patterns
    FRAUD_PATTERNS = [
        'unusual_amount',      # Amount much higher than normal
        'odd_hour',            # Transaction at unusual hours (2-5 AM)
        'distant_location',    # Transaction far from home
        'rapid_succession',    # Multiple transactions in short time
        'new_merchant',        # First time at this merchant type
    ]
    
    def __init__(self, seed: int = 42):
        """Initialize the generator with a random seed for reproducibility."""
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
    def _generate_normal_transaction(self, user_profile: dict) -> dict:
        """Generate a single normal transaction based on user profile."""
        # Select merchant category based on weights
        categories = list(self.MERCHANT_CATEGORIES.keys())
        weights = [self.MERCHANT_CATEGORIES[c]['weight'] for c in categories]
        category = np.random.choice(categories, p=weights)
        
        cat_info = self.MERCHANT_CATEGORIES[category]
        
        # Generate amount with some variation around user's typical spending
        base_amount = np.random.uniform(cat_info['min'], cat_info['max'])
        amount = base_amount * np.random.uniform(0.8, 1.2)
        
        # Generate timestamp - normal hours (7 AM to 11 PM)
        hour = np.random.choice(range(7, 23), p=self._hour_weights())
        minute = np.random.randint(0, 60)
        
        # Generate day of week - slightly more on weekends
        day_weights = [0.13, 0.13, 0.13, 0.13, 0.15, 0.17, 0.16]
        day_of_week = np.random.choice(range(7), p=day_weights)
        
        # Distance from home - usually close
        distance = np.random.exponential(5)  # Most transactions within 5km
        distance = min(distance, 50)  # Cap at 50km for normal
        
        return {
            'amount': round(amount, 2),
            'hour': hour,
            'minute': minute,
            'day_of_week': day_of_week,
            'merchant_category': category,
            'distance_from_home': round(distance, 2),
            'is_fraud': 0
        }
    
    def _generate_fraudulent_transaction(self, user_profile: dict) -> dict:
        """Generate a fraudulent transaction with suspicious patterns."""
        # Start with a base transaction
        transaction = self._generate_normal_transaction(user_profile)
        
        # Apply one or more fraud patterns
        patterns_to_apply = np.random.choice(
            self.FRAUD_PATTERNS, 
            size=np.random.randint(1, 4),
            replace=False
        )
        
        for pattern in patterns_to_apply:
            if pattern == 'unusual_amount':
                # Much higher amount than typical
                transaction['amount'] = round(
                    transaction['amount'] * np.random.uniform(5, 20), 2
                )
            elif pattern == 'odd_hour':
                # Transaction between 2-5 AM
                transaction['hour'] = np.random.randint(2, 5)
            elif pattern == 'distant_location':
                # Far from home
                transaction['distance_from_home'] = round(
                    np.random.uniform(500, 5000), 2
                )
            elif pattern == 'rapid_succession':
                # This will be handled in batch generation
                pass
            elif pattern == 'new_merchant':
                # Unusual category for this user
                unusual_cats = ['travel', 'online_shopping', 'entertainment']
                transaction['merchant_category'] = np.random.choice(unusual_cats)
        
        transaction['is_fraud'] = 1
        return transaction
    
    def _hour_weights(self) -> list:
        """Generate weights for transaction hours (7 AM to 11 PM)."""
        # More transactions during lunch and evening
        weights = [
            0.03,  # 7 AM
            0.05,  # 8 AM
            0.06,  # 9 AM
            0.07,  # 10 AM
            0.08,  # 11 AM
            0.10,  # 12 PM (lunch)
            0.09,  # 1 PM
            0.07,  # 2 PM
            0.06,  # 3 PM
            0.07,  # 4 PM
            0.08,  # 5 PM
            0.09,  # 6 PM (dinner)
            0.08,  # 7 PM
            0.04,  # 8 PM
            0.02,  # 9 PM
            0.01,  # 10 PM
        ]
        return weights
    
    def generate_dataset(
        self, 
        n_transactions: int = 1000, 
        fraud_ratio: float = 0.1,
        start_date: datetime = None
    ) -> pd.DataFrame:
        """
        Generate a complete dataset of transactions.
        
        Args:
            n_transactions: Total number of transactions to generate
            fraud_ratio: Proportion of fraudulent transactions (0.0 to 1.0)
            start_date: Starting date for transactions
            
        Returns:
            DataFrame with transaction data
        """
        if start_date is None:
            start_date = datetime.now() - timedelta(days=30)
        
        n_fraud = int(n_transactions * fraud_ratio)
        n_normal = n_transactions - n_fraud
        
        user_profile = {'avg_amount': 100, 'home_location': (0, 0)}
        
        transactions = []
        
        # Generate normal transactions
        for _ in range(n_normal):
            trans = self._generate_normal_transaction(user_profile)
            transactions.append(trans)
        
        # Generate fraudulent transactions
        for _ in range(n_fraud):
            trans = self._generate_fraudulent_transaction(user_profile)
            transactions.append(trans)
        
        # Shuffle transactions
        np.random.shuffle(transactions)
        
        # Create DataFrame
        df = pd.DataFrame(transactions)
        
        # Add derived features
        df = self._add_features(df)
        
        # Add timestamps
        df['timestamp'] = [
            start_date + timedelta(
                days=np.random.randint(0, 30),
                hours=row['hour'],
                minutes=row['minute']
            )
            for _, row in df.iterrows()
        ]
        
        return df
    
    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features for ML model."""
        # Is weekend
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
        
        # Is night (before 6 AM or after 10 PM)
        df['is_night'] = df['hour'].apply(lambda x: 1 if x < 6 or x >= 22 else 0)
        
        # Amount z-score (deviation from mean)
        mean_amount = df['amount'].mean()
        std_amount = df['amount'].std()
        df['amount_zscore'] = (df['amount'] - mean_amount) / std_amount
        
        # Log amount (for better distribution)
        df['log_amount'] = np.log1p(df['amount'])
        
        # Merchant category encoded
        category_map = {cat: i for i, cat in enumerate(self.MERCHANT_CATEGORIES.keys())}
        df['merchant_category_encoded'] = df['merchant_category'].map(category_map)
        
        # Distance category
        df['distance_category'] = pd.cut(
            df['distance_from_home'],
            bins=[0, 5, 20, 100, float('inf')],
            labels=['very_close', 'close', 'medium', 'far']
        )
        df['distance_category_encoded'] = df['distance_category'].cat.codes
        
        return df
    
    def generate_single_transaction(self, is_fraud: bool = False) -> dict:
        """Generate a single transaction for real-time simulation."""
        user_profile = {'avg_amount': 100, 'home_location': (0, 0)}
        
        if is_fraud:
            trans = self._generate_fraudulent_transaction(user_profile)
        else:
            trans = self._generate_normal_transaction(user_profile)
        
        # Add features
        trans['is_weekend'] = 1 if trans['day_of_week'] >= 5 else 0
        trans['is_night'] = 1 if trans['hour'] < 6 or trans['hour'] >= 22 else 0
        trans['log_amount'] = np.log1p(trans['amount'])
        
        category_map = {cat: i for i, cat in enumerate(self.MERCHANT_CATEGORIES.keys())}
        trans['merchant_category_encoded'] = category_map.get(trans['merchant_category'], 0)
        
        # Distance category
        if trans['distance_from_home'] <= 5:
            trans['distance_category_encoded'] = 0
        elif trans['distance_from_home'] <= 20:
            trans['distance_category_encoded'] = 1
        elif trans['distance_from_home'] <= 100:
            trans['distance_category_encoded'] = 2
        else:
            trans['distance_category_encoded'] = 3
        
        trans['timestamp'] = datetime.now()
        
        return trans


def save_dataset(df: pd.DataFrame, filepath: str) -> None:
    """Save dataset to CSV file."""
    df.to_csv(filepath, index=False)
    

def load_dataset(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV file."""
    return pd.read_csv(filepath, parse_dates=['timestamp'])
