"""
GenAI Alerts Module for Fraud Detection
Uses OpenAI API to generate user-friendly fraud alert messages.
"""

from openai import OpenAI
from typing import Optional, Dict, Any
import json


class FraudAlertGenerator:
    """Generates user-friendly fraud alert messages using OpenAI."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the alert generator.
        
        Args:
            api_key: OpenAI API key
        """
        self.api_key = api_key
        self.client: Optional[OpenAI] = None
        
        if api_key:
            self.client = OpenAI(api_key=api_key)
    
    def set_api_key(self, api_key: str) -> None:
        """Set or update the OpenAI API key."""
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key)
    
    def is_configured(self) -> bool:
        """Check if the API key is configured."""
        return self.client is not None and self.api_key is not None
    
    def generate_alert(
        self,
        transaction: Dict[str, Any],
        fraud_probability: float,
        anomaly_reasons: list,
        model: str = "gpt-3.5-turbo"
    ) -> str:
        """
        Generate a user-friendly fraud alert message.
        
        Args:
            transaction: Transaction details
            fraud_probability: Probability score from ML model
            anomaly_reasons: List of detected anomalies
            model: OpenAI model to use
            
        Returns:
            User-friendly alert message
        """
        if not self.is_configured():
            return self._generate_fallback_alert(transaction, fraud_probability, anomaly_reasons)
        
        # Prepare context for the LLM
        context = self._prepare_context(transaction, fraud_probability, anomaly_reasons)
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": """You are a friendly and professional bank security assistant. 
Your task is to alert customers about potentially fraudulent transactions in a clear, 
calm, and helpful manner. Follow these cognitive ergonomic principles:

1. Start with a clear severity indicator (🚨 for high risk, ⚠️ for medium)
2. Explain the concern in simple, non-technical language
3. List the specific suspicious patterns detected
4. Provide clear next steps the customer should take
5. Be reassuring - the customer's security is your priority
6. Keep the message concise but complete
7. Use bullet points for easy scanning

Important: Be empathetic and avoid causing unnecessary panic. The goal is to inform 
and protect, not to scare."""
                    },
                    {
                        "role": "user",
                        "content": f"""Generate a fraud alert message for this transaction:

Transaction Details:
{json.dumps(context, indent=2)}

Fraud Probability: {fraud_probability:.1%}
Detected Anomalies: {', '.join(anomaly_reasons)}

Create a friendly, clear alert message that explains the situation and suggests next steps."""
                    }
                ],
                max_tokens=500,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            # Fallback to template-based message on API error
            return self._generate_fallback_alert(
                transaction, fraud_probability, anomaly_reasons, str(e)
            )
    
    def _prepare_context(
        self, 
        transaction: Dict[str, Any], 
        fraud_probability: float,
        anomaly_reasons: list
    ) -> Dict[str, Any]:
        """Prepare transaction context for the LLM."""
        return {
            "amount": f"${transaction.get('amount', 0):.2f}",
            "merchant_type": transaction.get('merchant_category', 'Unknown'),
            "time": f"{transaction.get('hour', 0):02d}:{transaction.get('minute', 0):02d}",
            "day": self._get_day_name(transaction.get('day_of_week', 0)),
            "location": f"{transaction.get('distance_from_home', 0):.1f}km from usual location",
            "risk_level": self._get_risk_level(fraud_probability),
            "risk_score": f"{fraud_probability:.0%}"
        }
    
    def _get_day_name(self, day_of_week: int) -> str:
        """Convert day number to name."""
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        return days[day_of_week] if 0 <= day_of_week < 7 else 'Unknown'
    
    def _get_risk_level(self, probability: float) -> str:
        """Determine risk level from probability."""
        if probability >= 0.8:
            return "High"
        elif probability >= 0.5:
            return "Medium"
        else:
            return "Low"
    
    def _generate_fallback_alert(
        self,
        transaction: Dict[str, Any],
        fraud_probability: float,
        anomaly_reasons: list,
        error: str = None
    ) -> str:
        """Generate a template-based alert when API is unavailable."""
        
        # Determine severity
        if fraud_probability >= 0.8:
            severity_icon = "🚨"
            severity_text = "HIGH RISK"
            severity_color = "critical"
        elif fraud_probability >= 0.5:
            severity_icon = "⚠️"
            severity_text = "MEDIUM RISK"
            severity_color = "warning"
        else:
            severity_icon = "ℹ️"
            severity_text = "LOW RISK"
            severity_color = "info"
        
        # Build alert message
        alert = f"""
{severity_icon} **FRAUD ALERT - {severity_text}** {severity_icon}

We've detected a transaction that requires your attention.

**Transaction Details:**
- 💰 Amount: **${transaction.get('amount', 0):.2f}**
- 🏪 Merchant: {transaction.get('merchant_category', 'Unknown').replace('_', ' ').title()}
- 🕐 Time: {transaction.get('hour', 0):02d}:{transaction.get('minute', 0):02d}
- 📍 Location: {transaction.get('distance_from_home', 0):.1f}km from your usual area

**Why this was flagged:**
"""
        
        for reason in anomaly_reasons:
            alert += f"• {reason}\n"
        
        alert += f"""
**Risk Assessment:** {fraud_probability:.0%} probability of fraud

**Recommended Actions:**
1. ✅ If you made this transaction, no action needed
2. ❌ If you don't recognize this, contact your bank immediately
3. 🔒 Consider temporarily freezing your card as a precaution

*Your security is our priority. When in doubt, verify with your bank.*
"""
        
        if error:
            alert += f"\n\n*Note: AI-enhanced analysis temporarily unavailable. Using standard alert.*"
        
        return alert
    
    def generate_summary(self, transactions: list, fraud_count: int) -> str:
        """
        Generate a summary message for a batch of transactions.
        
        Args:
            transactions: List of processed transactions
            fraud_count: Number of fraudulent transactions detected
            
        Returns:
            Summary message
        """
        total = len(transactions)
        
        if fraud_count == 0:
            return f"""
✅ **All Clear!**

We analyzed {total} transactions and found no suspicious activity.

Your account appears secure. Continue enjoying safe banking!
"""
        else:
            return f"""
⚠️ **Security Summary**

Analyzed: {total} transactions
Flagged: {fraud_count} suspicious transaction(s)

Please review the flagged transactions above and take appropriate action.
"""
