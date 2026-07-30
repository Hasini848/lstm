# Spam SMS Streamlit App

This workspace contains a Streamlit app that loads the provided SMS dataset from the archive folder and predicts whether new messages are likely spam or ham.

## Files
- app.py: the Streamlit entry point
- src/spam_model.py: dataset loading, model training, and prediction helpers
- requirements.txt: Python dependencies
- .streamlit/config.toml: Streamlit server settings

## Run locally
1. Install dependencies:
   pip install -r requirements.txt
2. Start the app:
   streamlit run app.py
