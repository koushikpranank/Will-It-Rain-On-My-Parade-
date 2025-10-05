# 🛰️ NASA Weather Prediction - Application Guide

## 1. Streamlit Web App
File: `weather_app_streamlit.py`
- Install: `pip install streamlit plotly joblib`
- Run: `streamlit run weather_app_streamlit.py`
- Access: http://localhost:8501

## 2. Flask Web API
File: `weather_app_flask.py`
- Install: `pip install flask flask-cors joblib tensorflow`
- Run: `python weather_app_flask.py`
- Access: http://localhost:5000

## 3. Desktop GUI
File: `weather_app_desktop.py`
- Install: `pip install joblib tensorflow matplotlib`
- Run: `python weather_app_desktop.py`

## Common Steps
1. Train model once: `python train_weather_model.py`
2. Ensure files exist in same folder: 
   - `weather_model.h5`, `scaler.pkl`, `feature_columns.pkl`, `model_metadata.pkl`

---

### Features All Apps Share
- Load pre-trained LSTM model instantly
- 24-hour extreme-weather probability forecast
- Interactive charts / GUI interface
- Real NASA EONET data for active severe events

Choose the application that best fits your deployment scenario and impress judges at the NASA Space Apps Challenge! 🚀
