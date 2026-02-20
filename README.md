# 🔒 AI Fraud Detection System

A fraud detection simulation system powered by **Machine Learning** and **Generative AI**, built with Python and Streamlit.

## 🎯 Features

- **📊 Data Generation** — Create realistic synthetic bank transactions with configurable fraud ratios
- **🧠 Model Training** — Train a Logistic Regression model (scikit-learn) to detect fraud patterns
- **🎮 Fraud Simulation** — Run real-time fraud detection with AI-powered alerts
- **⚙️ Settings** — Configure OpenAI API key and system preferences

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| **ML / AI** | Scikit-learn (Logistic Regression), OpenAI GPT |
| **Data** | Pandas, NumPy |
| **Frontend** | Streamlit, Plotly |
| **Utilities** | python-dotenv, joblib |

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- An OpenAI API key (for GenAI-powered fraud alerts)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/demo-fraude-genIA.git
   cd demo-fraude-genIA
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your OpenAI API key.

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure

```
demo-fraude-genIA/
├── app.py                          # Main Streamlit entry point
├── pages/
│   ├── 1_📊_Data_Generation.py     # Synthetic transaction generator
│   ├── 2_🧠_Model_Training.py     # ML model training interface
│   ├── 3_🎮_Fraud_Simulation.py   # Real-time fraud simulation
│   └── 4_⚙️_Settings.py          # App configuration
├── src/
│   ├── data_generator.py          # Transaction data generation logic
│   ├── ml_model.py                # Logistic Regression fraud model
│   ├── genai_alerts.py            # OpenAI-powered alert generation
│   └── utils.py                   # Shared utilities
├── docs/                          # Documentation
├── data/                          # Generated datasets (git-ignored)
├── models/                        # Trained models (git-ignored)
├── requirements.txt
├── .env.example
└── .gitignore
```

## 📝 License

This project is for demonstration and educational purposes.
