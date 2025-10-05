#!/usr/bin/env python3
"""
🛰️ NASA Weather Prediction - PREDICTION MODE with Location Inputs
=============================================================
Fast weather prediction using pre-trained model + location.
Run this after 'train_weather_model.py'.

Usage: python predict_weather.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
import joblib
import os

print("🔮 NASA Weather Prediction - Prediction Mode with Location")
print("=" * 50)

def check_model_files():
    files = ['weather_model.h5', 'scaler.pkl', 'feature_columns.pkl', 'model_metadata.pkl']
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        print("❌ Missing model files:", ', '.join(missing))
        print("Run 'train_weather_model.py' first!")
        return False
    print("✅ All model files found!")
    return True

def load_trained_model():
    try:
        model = tf.keras.models.load_model('weather_model.h5')
        scaler = joblib.load('scaler.pkl')
        feature_columns = joblib.load('feature_columns.pkl')
        metadata = joblib.load('model_metadata.pkl')
        print(f"✅ Model loaded (trained on {metadata['training_date']})")
        print(f"Test accuracy: {metadata['test_accuracy']:.3f}")
        return model, scaler, feature_columns, metadata
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None, None

def generate_recent_weather_data(target_date, latitude, longitude, days_back=21):
    """Generate weather data including location for last days_back days"""
    print(f"🌡️ Generating weather data for {days_back} days before {target_date} at lat={latitude}, lon={longitude}")
    target_dt = datetime.strptime(target_date, '%Y-%m-%d')
    start = target_dt - timedelta(days=days_back)
    dates = pd.date_range(start=start, end=target_dt - timedelta(days=1), freq='D')

    data = []
    np.random.seed(42)
    for date in dates:
        doy = date.timetuple().tm_yday
        month = date.month
        weekday = date.weekday()

        # Temp influenced by latitude and seasonal pattern
        base_temp = 20 + 12*np.sin(2*np.pi*doy/365) + 3*np.sin(4*np.pi*doy/365) - abs(latitude)*0.3
        temperature = base_temp + np.random.normal(0, 4)

        # Humidity with regional influences
        humidity_base = 70 - 0.3*temperature + 10*np.sin(2*np.pi*doy/365)
        humidity = np.clip(humidity_base + np.random.normal(0, 12), 10, 100)

        pressure_base = 1013 + 5*np.sin(2*np.pi*doy/365) - latitude*0.05
        pressure = pressure_base + np.random.normal(0, 8)

        wind_base = 3 + 2*np.sin(2*np.pi*doy/365 + np.pi/4)
        wind_speed = max(0, wind_base + np.random.exponential(2))

        solar_radiation = max(0, 200 + 150*np.sin(2*np.pi*doy/365) + np.random.normal(0, 30))
        cloud_cover = np.clip(80 - 0.2*solar_radiation + np.random.normal(0, 15), 0, 100)
        visibility = np.clip(15 - 0.1*humidity + np.random.normal(0, 2), 0.5, 20)
        uv_index = max(0, (solar_radiation/25)*(1-cloud_cover/100) + np.random.normal(0, 1))

        data.append([
            date, latitude, longitude, temperature, humidity, pressure, wind_speed,
            solar_radiation, cloud_cover, visibility, uv_index,
            doy, month, weekday
        ])

    df = pd.DataFrame(data, columns=[
        'date', 'latitude', 'longitude', 'temperature', 'humidity', 'pressure', 'wind_speed',
        'solar_radiation', 'cloud_cover', 'visibility', 'uv_index',
        'day_of_year', 'month', 'day_of_week'
    ])

    df['temp_7d_avg'] = df['temperature'].rolling(7, min_periods=1).mean()
    df['humidity_7d_avg'] = df['humidity'].rolling(7, min_periods=1).mean()
    df['pressure_7d_avg'] = df['pressure'].rolling(7, min_periods=1).mean()
    df['temp_change'] = df['temperature'].diff().fillna(0)
    df['pressure_change'] = df['pressure'].diff().fillna(0)
    df['humidity_change'] = df['humidity'].diff().fillna(0)
    print(f"✅ Generated weather data for location at lat={latitude}, lon={longitude}")
    return df

def predict_daily_weather(model, scaler, feature_columns, weather_data, target_date):
    print(f"🔮 Predicting weather probabilities for {target_date}...")
    target_dt = datetime.strptime(target_date, '%Y-%m-%d')
    features = weather_data[feature_columns].values[-21:]
    scaled = scaler.transform(features)
    hours = pd.date_range(start=target_dt, periods=24, freq='H')
    hourly_probs = []

    for hour in range(24):
        hour_factor = np.sin(2 * np.pi * hour / 24)
        var_features = features[-1].copy()
        # Hourly variation adjustments
        var_features[0] += 3 * hour_factor  # temp
        var_features[1] -= 2 * hour_factor  # humidity
        var_features += np.random.normal(0, 0.1, len(var_features))
        scaled[-1] = scaler.transform(var_features.reshape(1, -1))[0]
        X_input = scaled.reshape(1, 21, len(feature_columns))
        prob = model.predict(X_input, verbose=0)[0][0]
        hourly_probs.append(prob)

    results_df = pd.DataFrame({
        'datetime': hours,
        'extreme_weather_probability': hourly_probs,
        'risk_level': ['High' if p > 0.7 else 'Medium' if p > 0.3 else 'Low' for p in hourly_probs]
    })

    summary = {
        'date': target_date,
        'average_probability': np.mean(hourly_probs),
        'maximum_probability': np.max(hourly_probs),
        'high_risk_hours': sum(p > 0.7 for p in hourly_probs),
        'overall_risk': 'High' if np.max(hourly_probs) > 0.7 else 'Medium' if np.mean(hourly_probs) > 0.3 else 'Low',
        'confidence': 'High' if abs(np.mean(hourly_probs) - 0.5) > 0.3 else 'Medium'
    }
    print(f"✅ Prediction complete!")
    return results_df, summary

def main():
    if not check_model_files():
        return
    model, scaler, feature_columns, metadata = load_trained_model()
    if model is None:
        return
    while True:
        user_input = input("\nEnter date and location as 'YYYY-MM-DD, lat, lon' or 'quit': ").strip()
        if user_input.lower() in ['quit','q','exit']:
            print("👋 Bye!")
            break
        try:
            date_str, lat_str, lon_str = [x.strip() for x in user_input.split(',')]
            datetime.strptime(date_str, '%Y-%m-%d')  # validate date
            latitude = float(lat_str)
            longitude = float(lon_str)
        except:
            print("❌ Invalid format. Use 'YYYY-MM-DD, lat, lon'.")
            continue
        weather_df = generate_recent_weather_data(date_str, latitude, longitude)
        hourly_results, summary = predict_daily_weather(model, scaler, feature_columns, weather_df, date_str)
        # Show results
        print(f"\nSummary for {date_str} at lat={latitude}, lon={longitude}:")
        print(f"Avg prob: {summary['average_probability']:.1%}")
        print(f"Max prob: {summary['maximum_probability']:.1%}")
        print(f"High risk hours: {summary['high_risk_hours']}/24")
        print(f"Overall risk: {summary['overall_risk']}")
        print(f"Confidence: {summary['confidence']}")
        print("Hourly predictions:")
        for _, row in hourly_results.iterrows():
            print(f"{row['datetime'].strftime('%H:%M')}: {row['extreme_weather_probability']:.1%} ({row['risk_level']})")
        save_csv = input("Save results to CSV? (y/n): ").lower()
        if save_csv.startswith('y'):
            filename = f"prediction_{date_str}_{latitude}_{longitude}.csv"
            hourly_results.to_csv(filename, index=False)
            print(f"Results saved: {filename}")

if __name__ == "__main__":
    print("🌟 NASA Weather Prediction - Prediction Mode")
    main()
