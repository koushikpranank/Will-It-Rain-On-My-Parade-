# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from datetime import datetime
# import numpy as np
# import pandas as pd
# import joblib
# import tensorflow as tf

# app = Flask(__name__)
# CORS(app)  # enable CORS for all routes

# model = None
# scaler = None
# feature_columns = None

# def load_model_and_components():
#     global model, scaler, feature_columns
#     model = tf.keras.models.load_model('weather_model.h5')
#     scaler = joblib.load('scaler.pkl')
#     feature_columns = joblib.load('feature_columns.pkl')

# def generate_recent_weather_data(target_date, latitude, longitude, days_back=21):
#     target_dt = datetime.strptime(target_date, '%Y-%m-%d')
#     start = target_dt - pd.Timedelta(days=days_back)
#     dates = pd.date_range(start=start, end=target_dt - pd.Timedelta(days=1), freq='D')

#     data = []
#     np.random.seed(42)
#     for date in dates:
#         doy = date.timetuple().tm_yday
#         month = date.month
#         weekday = date.weekday()

#         base_temp = 20 + 12*np.sin(2*np.pi*doy/365) + 3*np.sin(4*np.pi*doy/365) - abs(latitude)*0.3
#         temperature = base_temp + np.random.normal(0,4)

#         humidity_base = 70 - 0.3*temperature + 10*np.sin(2*np.pi*doy/365)
#         humidity = np.clip(humidity_base + np.random.normal(0,12), 10,100)

#         pressure_base = 1013 + 5*np.sin(2*np.pi*doy/365) - latitude*0.05
#         pressure = pressure_base + np.random.normal(0,8)

#         wind_base = 3 + 2*np.sin(2*np.pi*doy/365 + np.pi/4)
#         wind_speed = max(0, wind_base + np.random.exponential(2))

#         solar_radiation = max(0, 200 + 150*np.sin(2*np.pi*doy/365) + np.random.normal(0,30))
#         cloud_cover = np.clip(80 - 0.2*solar_radiation + np.random.normal(0,15), 0,100)
#         visibility = np.clip(15 - 0.1*humidity + np.random.normal(0,2), 0.5,20)
#         uv_index = max(0, (solar_radiation/25)*(1-cloud_cover/100) + np.random.normal(0,1))

#         data.append([date, latitude, longitude, temperature, humidity, pressure, wind_speed,
#                      solar_radiation, cloud_cover, visibility, uv_index,
#                      doy, month, weekday])

#     df = pd.DataFrame(data, columns=[
#         'date','latitude','longitude','temperature','humidity','pressure','wind_speed',
#         'solar_radiation','cloud_cover','visibility','uv_index',
#         'day_of_year','month','day_of_week'
#     ])
#     df['temp_7d_avg']    = df['temperature'].rolling(7,min_periods=1).mean()
#     df['humidity_7d_avg']= df['humidity'].rolling(7,min_periods=1).mean()
#     df['pressure_7d_avg']= df['pressure'].rolling(7,min_periods=1).mean()
#     df['temp_change']    = df['temperature'].diff().fillna(0)
#     df['pressure_change']= df['pressure'].diff().fillna(0)
#     df['humidity_change']= df['humidity'].diff().fillna(0)
#     return df

# def predict_daily_weather(model, scaler, feature_columns, weather_df, target_date):
#     features = weather_df[feature_columns].values[-21:]
#     scaled = scaler.transform(features)
#     hours = pd.date_range(start=datetime.strptime(target_date,'%Y-%m-%d'), periods=24, freq='H')

#     hourly = []
#     for h in range(24):
#         factor = np.sin(2*np.pi*h/24)
#         var = features[-1].copy()
#         var[feature_columns.index('temperature')] += 3*factor
#         var[feature_columns.index('humidity')]    -= 2*factor
#         var += np.random.normal(0,0.1,len(var))

#         scaled[-1] = scaler.transform(var.reshape(1,-1))[0]
#         X = scaled.reshape(1,21,len(feature_columns))
#         extreme_prob = float(model.predict(X,verbose=0)[0][0])

#         # Simulated rain probability inversely correlated to solar radiation and temp (example)
#         solar_idx = feature_columns.index('solar_radiation')
#         temperature_idx = feature_columns.index('temperature')
#         solar = var[solar_idx]
#         temp = var[temperature_idx]
#         rain_prob = max(0, min(1, 0.5 - 0.005 * solar + 0.01 * (25 - temp)))

#         # Simulated sun probability correlated to solar radiation
#         sun_prob = max(0, min(1, solar / 400))

#         # Simulated wind probability normalized from wind speed var
#         wind_idx = feature_columns.index('wind_speed')
#         wind_speed = var[wind_idx]
#         wind_prob = max(0, min(1, wind_speed / 20))

#         # Determine overall risk from extreme_prob
#         risk = 'High' if extreme_prob > 0.7 else 'Medium' if extreme_prob > 0.3 else 'Low'

#         hourly.append({
#             'datetime': hours[h].isoformat(),
#             'rain': rain_prob,
#             'sun': sun_prob,
#             'wind': wind_prob,
#             'extreme_weather': extreme_prob,
#             'risk': risk
#         })

#     return hourly

# @app.route("/api/predict")
# def api_predict():
#     try:
#         lat = float(request.args.get('lat'))
#         lon = float(request.args.get('lon'))
#         date = request.args.get('date')
#         datetime.strptime(date,'%Y-%m-%d')

#         df = generate_recent_weather_data(date,lat,lon)
#         hourly = predict_daily_weather(model,scaler,feature_columns,df,date)
#         return jsonify({'hourly':hourly})
#     except Exception as e:
#         return jsonify({'error':str(e)}),400

# if __name__ == "__main__":
#     print("Loading model...")
#     load_model_and_components()
#     app.run(host="0.0.0.0", port=5023, debug=True)

#!/usr/bin/env python3
"""
🛰️ NASA Weather Prediction - Prediction API
================================================================
This Flask application serves the trained regional weather models for India.
It receives location and date, determines the correct climate zone,
and returns a prediction using the corresponding specialized model.

Prerequisites:
- pip install flask tensorflow joblib numpy pandas scikit-learn geopy Flask-Cors

To Run:
1. Make sure the `trained_models_advanced` directory from the training
   script is in the same folder as this file.
2. Run the command: `python app.py`
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
import joblib
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from geopy.distance import geodesic

# --- App Initialization ---
app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing for the React frontend

# --- Global Model and Data Storage ---
MODELS = {}
SCALERS = {}
FEATURES = {}
MODEL_DIR = 'trained_models_advanced'

# --- Climate Zone Definitions (for classification) ---
# We define the "center" of each zone to classify incoming coordinates.
INDIAN_CLIMATE_ZONES = {
    "north": {"center": (30.0, 78.0), "temp_mod": -5, "humidity_mod": -10},
    "west_central": {"center": (22.0, 75.0), "temp_mod": +8, "humidity_mod": -15},
    "south": {"center": (13.0, 79.0), "temp_mod": +6, "humidity_mod": +15},
    "east": {"center": (24.0, 88.0), "temp_mod": +2, "humidity_mod": +20}
}

LOOK_BACK = 30 # Must match the look_back used during training

# --- Model Loading ---

def load_all_models():
    """Load all trained regional models, scalers, and feature lists from disk."""
    print("🧠 Loading all regional models...")
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(f"Model directory '{MODEL_DIR}' not found. Please run the training script first.")

    for zone_name in INDIAN_CLIMATE_ZONES.keys():
        model_path = os.path.join(MODEL_DIR, f'weather_model_india_{zone_name}.h5')
        scaler_path = os.path.join(MODEL_DIR, f'scaler_india_{zone_name}.pkl')
        features_path = os.path.join(MODEL_DIR, f'features_india_{zone_name}.pkl')

        if os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(features_path):
            print(f"   -> Loading model for zone: {zone_name.upper()}")
            MODELS[zone_name] = tf.keras.models.load_model(model_path)
            SCALERS[zone_name] = joblib.load(scaler_path)
            FEATURES[zone_name] = joblib.load(features_path)
        else:
            print(f"   ⚠️ WARNING: Model files for zone '{zone_name}' not found. This zone will be unavailable.")
    
    print("✅ All available models loaded successfully.")

# --- Core Logic ---

def classify_zone(lat, lon):
    """Determine the closest climate zone based on geographic coordinates."""
    target_coords = (lat, lon)
    closest_zone = None
    min_distance = float('inf')

    for zone_name, config in INDIAN_CLIMATE_ZONES.items():
        zone_center = config['center']
        distance = geodesic(target_coords, zone_center).kilometers
        if distance < min_distance:
            min_distance = distance
            closest_zone = zone_name
            
    return closest_zone

def generate_prediction_input(lat, lon, date_str, zone_name, look_back):
    """Generates the required sequence of historical data for a prediction."""
    end_date = datetime.strptime(date_str, '%Y-%m-%d')
    start_date = end_date - timedelta(days=look_back - 1)
    
    dates = pd.date_range(start=start_date, end=end_date)
    data = []
    np.random.seed(42) # Use same seed as training for consistency in simulation
    
    zone_config = INDIAN_CLIMATE_ZONES[zone_name]

    for date in dates:
        doy = date.timetuple().tm_yday
        base_temp = 28 - (lat - 20) * 0.8 + 15 * np.sin(2 * np.pi * (doy - 80) / 365) + zone_config['temp_mod']
        temperature = base_temp + np.random.normal(0, 3)
        humidity_base = 65 - (temperature - 25) * 0.5 + 20 * np.sin(2 * np.pi * (doy - 150) / 365) + zone_config['humidity_mod']
        humidity = np.clip(humidity_base + np.random.normal(0, 10), 15, 100)
        dew_point = temperature - ((100 - humidity) / 5.)
        pressure_base = 1010 - 5 * np.sin(2 * np.pi * (doy - 100) / 365)
        pressure = pressure_base + np.random.normal(0, 4)
        solar_radiation = np.maximum(0, 300 - (lat-20)*5 + 250 * np.sin(2 * np.pi * (doy - 80) / 365) + np.random.normal(0, 50))
        cloud_cover = np.clip(70 - 0.15 * solar_radiation + 0.2 * humidity + np.random.normal(0, 15), 0, 100)
        visibility = np.clip(20 - 0.15 * humidity - 0.05 * cloud_cover + np.random.normal(0, 3), 1, 30)
        uv_index = np.maximum(0, (solar_radiation / 40) * (1 - 0.75 * (cloud_cover / 100)) + np.random.normal(0, 0.5))
        wind_base = 4 + 3 * np.sin(2 * np.pi * doy / 365)
        wind_speed = np.maximum(0, wind_base + np.random.exponential(2))
        wind_direction_deg = (doy % 360) + np.random.uniform(-30, 30)
        wind_dir_sin = np.sin(np.deg2rad(wind_direction_deg))
        wind_dir_cos = np.cos(np.deg2rad(wind_direction_deg))
        soil_moisture = np.clip(0.5 + 0.3 * np.sin(2 * np.pi * (doy - 180) / 365) + np.random.normal(0, 0.1), 0.1, 0.9)
        
        data.append([lat, lon, temperature, humidity, dew_point, pressure, solar_radiation, cloud_cover, visibility, uv_index, wind_speed, wind_dir_sin, wind_dir_cos, soil_moisture])

    base_features = ['latitude', 'longitude', 'temperature', 'humidity', 'dew_point', 'pressure', 'solar_radiation', 'cloud_cover', 'visibility', 'uv_index', 'wind_speed', 'wind_dir_sin', 'wind_dir_cos', 'soil_moisture']
    df = pd.DataFrame(data, columns=base_features)

    feature_gen_cols = ['temperature', 'humidity', 'dew_point', 'pressure', 'solar_radiation', 'visibility', 'wind_speed']
    for col in feature_gen_cols:
        df[f'{col}_change_1d'] = df[col].diff().fillna(0)
        df[f'{col}_change_3d'] = df[col].diff(3).fillna(0)
        df[f'{col}_rolling_mean_7d'] = df[col].rolling(7, min_periods=1).mean()
        df[f'{col}_rolling_std_7d'] = df[col].rolling(7, min_periods=1).std().fillna(0)
        
    # Ensure the columns are in the exact same order as during training
    ordered_features = FEATURES[zone_name]
    df = df[ordered_features]
    
    return df.values


# --- API Endpoint ---

@app.route('/api/predict', methods=['GET'])
def predict():
    # 1. Get arguments from the request
    try:
        lat = float(request.args.get('lat'))
        lon = float(request.args.get('lon'))
        date_str = request.args.get('date')
        if not all([lat, lon, date_str]):
            raise ValueError("Missing required parameters: lat, lon, date")
    except (TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid input parameters: {e}"}), 400

    # 2. Classify the zone
    zone = classify_zone(lat, lon)
    if zone not in MODELS:
        return jsonify({"error": f"The classified zone '{zone}' does not have a trained model available."}), 500
    
    print(f"Received request for ({lat:.2f}, {lon:.2f}) on {date_str}. Classified as ZONE: {zone.upper()}")

    try:
        # 3. Generate the input sequence
        input_data = generate_prediction_input(lat, lon, date_str, zone, LOOK_BACK)
        
        # 4. Scale the data using the correct regional scaler
        scaler = SCALERS[zone]
        scaled_data = scaler.transform(input_data)
        
        # 5. Reshape for LSTM: (1, look_back, num_features)
        reshaped_data = np.expand_dims(scaled_data, axis=0)
        
        # 6. Make prediction
        model = MODELS[zone]
        prediction_prob = model.predict(reshaped_data)[0][0]
        
        # This is a placeholder for a more complex prediction if needed
        # For now, we only predict the probability of 'extreme_weather'
        hourly_predictions = []
        for i in range(24):
             # Simple simulation for hourly changes, replace with a more sophisticated model if needed
            hourly_prob = prediction_prob * (1 + 0.1 * np.sin(2 * np.pi * i / 24))
            hourly_predictions.append({
                "datetime": f"{date_str}T{i:02d}:00:00",
                "extreme_weather": float(np.clip(hourly_prob, 0, 1)),
                 # Add dummy values for other weather types for frontend compatibility
                "rain": float(np.clip(hourly_prob * 0.6 + np.random.rand() * 0.1, 0, 1)),
                "sun": float(np.clip(0.8 - hourly_prob * 0.7 + np.random.rand() * 0.1, 0, 1)),
                "wind": float(np.clip(hourly_prob * 0.4 + np.random.rand() * 0.2, 0, 1)),
            })

        # 7. Return the result
        return jsonify({
            "zone_classified": zone,
            "prediction_probability_extreme": float(prediction_prob),
            "hourly": hourly_predictions
        })

    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return jsonify({"error": "An internal error occurred. Please check the server logs."}), 500


if __name__ == '__main__':
    load_all_models()
    # To run in a production environment, use a proper WSGI server like Gunicorn or Waitress
    app.run(host='0.0.0.0', port=5023, debug=True)
