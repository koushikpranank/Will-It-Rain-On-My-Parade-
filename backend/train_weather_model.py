#!/usr/bin/env python3
"""
🛰️ NASA Weather Prediction - ADVANCED INDIA REGIONAL TRAINING
================================================================
This script trains separate, high-accuracy, deep learning models for
different climate zones in India. It now dynamically fetches city
coordinates using an API and generates a highly complex, feature-rich
dataset for superior model performance.

Prerequisites:
- pip install geopy

Creates:
- A `trained_models_advanced` directory.
- For each zone: weather_model.h5, scaler.pkl, features.pkl.

Usage: python train_indian_models.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, TensorBoard
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import time
from geopy.geocoders import Nominatim

# --- Configuration ---

# List of city names for each climate zone. Coordinates will be fetched via API.
INDIAN_CLIMATE_ZONES = {
    "north": {
        "cities": [
            "Delhi", "Shimla", "Lucknow", "Srinagar", "Jammu", "Chandigarh",
            "Amritsar", "Dehradun", "Varanasi", "Leh"
        ],
        "temp_mod": -5, "humidity_mod": -10, "desc": "Himalayan/Subtropical"
    },
    "west_central": {
        "cities": [
            "Jaipur", "Mumbai", "Nagpur", "Ahmedabad", "Pune", "Surat",
            "Bhopal", "Indore", "Jodhpur", "Raipur"
        ],
        "temp_mod": +8, "humidity_mod": -15, "desc": "Arid/Coastal/Semi-Arid"
    },
    "south": {
        "cities": [
            "Chennai", "Bangalore", "Hyderabad", "Kochi", "Thiruvananthapuram",
            "Madurai", "Coimbatore", "Visakhapatnam", "Vijayawada"
        ],
        "temp_mod": +6, "humidity_mod": +15, "desc": "Tropical Wet/Dry"
    },
    "east": {
        "cities": [
            "Kolkata", "Guwahati", "Patna", "Bhubaneswar", "Ranchi", "Shillong",
            "Agartala", "Aizawl"
        ],
        "temp_mod": +2, "humidity_mod": +20, "desc": "Humid Subtropical & Monsoon"
    }
}

LOOK_BACK = 30
DAYS_TO_GENERATE = 10000 # Increased dataset size for more robust training
EPOCHS = 100

# --- API Data Fetching ---

def fetch_city_coordinates(zones):
    """
    Uses the Nominatim API (via geopy) to fetch latitude and longitude for cities.
    This function populates the 'cities' dictionary with coordinate tuples.
    """
    print("\n🌍 Fetching city coordinates using Nominatim API...")
    geolocator = Nominatim(user_agent="nasa_weather_predictor_training_v3")
    updated_zones = zones.copy()

    for zone_name, config in updated_zones.items():
        city_coords = {}
        city_names = config["cities"] # Get the list of names
        print(f"--- Processing Zone: {zone_name.title()} ---")
        for city_name in city_names:
            try:
                print(f"   Querying for {city_name}...")
                location = geolocator.geocode(f"{city_name}, India")
                if location:
                    city_coords[city_name.lower()] = (location.latitude, location.longitude)
                    print(f"      ✅ Found: ({location.latitude:.2f}, {location.longitude:.2f})")
                else:
                    print(f"      ⚠️ Could not find coordinates for {city_name}.")
                time.sleep(1)  # Rate limit to be respectful to the API provider
            except Exception as e:
                print(f"      ❌ Error fetching coordinates for {city_name}: {e}")
        # Replace the list of names with the dictionary of names and coordinates
        updated_zones[zone_name]["cities"] = city_coords

    print("\n✅ All city coordinates fetched successfully.\n")
    return updated_zones


# --- Advanced Data Generation ---

def create_advanced_regional_data(days, zone_name, config):
    """Create a highly realistic and feature-rich dataset for a specific Indian climate zone."""
    print(f"🌡️ Creating {days} days of advanced weather data for zone: {config['desc']}")
    
    dates = pd.date_range(end=datetime.today(), periods=days)
    data = []
    np.random.seed(42)

    city_names = list(config['cities'].keys())
    if not city_names:
        print(f"SKIPPING ZONE {zone_name.upper()}: No cities with coordinates found.")
        return pd.DataFrame()

    for date in dates:
        city = np.random.choice(city_names)
        latitude, longitude = config['cities'][city]
        doy = date.timetuple().tm_yday
        
        # --- Simulate a wide array of meteorological features ---
        base_temp = 28 - (latitude - 20) * 0.8 + 15 * np.sin(2 * np.pi * (doy - 80) / 365) + config['temp_mod']
        temperature = base_temp + np.random.normal(0, 3)
        
        humidity_base = 65 - (temperature - 25) * 0.5 + 20 * np.sin(2 * np.pi * (doy - 150) / 365) + config['humidity_mod']
        humidity = np.clip(humidity_base + np.random.normal(0, 10), 15, 100)
        
        dew_point = temperature - ((100 - humidity) / 5.)
        
        pressure_base = 1010 - 5 * np.sin(2 * np.pi * (doy - 100) / 365)
        pressure = pressure_base + np.random.normal(0, 4)
        
        solar_radiation = np.maximum(0, 300 - (latitude-20)*5 + 250 * np.sin(2 * np.pi * (doy - 80) / 365) + np.random.normal(0, 50))
        
        cloud_cover = np.clip(70 - 0.15 * solar_radiation + 0.2 * humidity + np.random.normal(0, 15), 0, 100)
        
        visibility = np.clip(20 - 0.15 * humidity - 0.05 * cloud_cover + np.random.normal(0, 3), 1, 30)

        uv_index = np.maximum(0, (solar_radiation / 40) * (1 - 0.75 * (cloud_cover / 100)) + np.random.normal(0, 0.5))
        
        wind_base = 4 + 3 * np.sin(2 * np.pi * doy / 365)
        wind_speed = np.maximum(0, wind_base + np.random.exponential(2))
        wind_direction_deg = (doy % 360) + np.random.uniform(-30, 30)
        wind_dir_sin = np.sin(np.deg2rad(wind_direction_deg))
        wind_dir_cos = np.cos(np.deg2rad(wind_direction_deg))
        
        soil_moisture = np.clip(0.5 + 0.3 * np.sin(2 * np.pi * (doy - 180) / 365) + np.random.normal(0, 0.1), 0.1, 0.9)
        
        is_extreme = (temperature > 42 and humidity > 70) or \
                     (temperature < 2 and wind_speed > 20) or \
                     (wind_speed > 30) or \
                     (pressure < 990) or \
                     (visibility < 1.5) or \
                     (humidity > 98 and temperature > 28)
        extreme_weather = 1 if is_extreme else 0
        
        data.append([date, latitude, longitude, temperature, humidity, dew_point, pressure, solar_radiation, cloud_cover, visibility, uv_index, wind_speed, wind_dir_sin, wind_dir_cos, soil_moisture, extreme_weather])
    
    df = pd.DataFrame(data, columns=['date', 'latitude', 'longitude', 'temperature', 'humidity', 'dew_point', 'pressure', 'solar_radiation', 'cloud_cover', 'visibility', 'uv_index', 'wind_speed', 'wind_dir_sin', 'wind_dir_cos', 'soil_moisture', 'extreme_weather'])
    
    # Generate rolling features for all key physical parameters
    feature_gen_cols = ['temperature', 'humidity', 'dew_point', 'pressure', 'solar_radiation', 'visibility', 'wind_speed']
    for col in feature_gen_cols:
        df[f'{col}_change_1d'] = df[col].diff().fillna(0)
        df[f'{col}_change_3d'] = df[col].diff(3).fillna(0)
        df[f'{col}_rolling_mean_7d'] = df[col].rolling(7, min_periods=1).mean()
        df[f'{col}_rolling_std_7d'] = df[col].rolling(7, min_periods=1).std().fillna(0)
        
    print(f"✅ Advanced dataset created for {config['desc']}. Total features: {len(df.columns)}")
    return df.dropna()

def prepare_data_for_lstm(df, look_back):
    """Prepare data sequences for a deep learning LSTM model."""
    print(f"🔧 Preparing LSTM sequences (look_back={look_back})...")
    
    feature_columns = [col for col in df.columns if col not in ['date', 'extreme_weather']]
    X_raw = df[feature_columns].values
    y = df['extreme_weather'].values
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    X_seq, y_seq = [], []
    for i in range(look_back, len(X_scaled)):
        X_seq.append(X_scaled[i - look_back:i])
        y_seq.append(y[i])
        
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), scaler, feature_columns

def build_deeper_model(input_shape):
    """Define and compile a deeper, more powerful LSTM model."""
    print("🧠 Building Deeper LSTM model...")
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        BatchNormalization(),
        LSTM(64, return_sequences=True),
        Dropout(0.3),
        BatchNormalization(),
        LSTM(32),
        Dropout(0.3),
        BatchNormalization(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=1e-3, decay_steps=10000, decay_rate=0.9
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss='binary_crossentropy',
        metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
    )
    return model

# --- Main Training Loop ---

def main():
    print("🚀 NASA Weather Prediction - ADVANCED India Regional Training 🇮🇳")
    print("=" * 65)
    
    global INDIAN_CLIMATE_ZONES
    INDIAN_CLIMATE_ZONES = fetch_city_coordinates(INDIAN_CLIMATE_ZONES)
    
    output_dir = 'trained_models_advanced'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for zone_name, config in INDIAN_CLIMATE_ZONES.items():
        print(f"\n\n--- Starting Training for Zone: {zone_name.upper()} ({config['desc']}) ---")
        
        df = create_advanced_regional_data(days=DAYS_TO_GENERATE, zone_name=zone_name, config=config)
        
        if df.empty:
            continue
        
        X, y, scaler, features = prepare_data_for_lstm(df, look_back=LOOK_BACK)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        
        print(f"   Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
        
        model = build_deeper_model((X_train.shape[1], X_train.shape[2]))
        
        log_dir = os.path.join("logs", "fit", datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{zone_name}")
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=7, min_lr=1e-6),
            TensorBoard(log_dir=log_dir, histogram_freq=1)
        ]
        
        history = model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=64,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=2
        )
        
        print(f"\n📈 Evaluating model for {zone_name.upper()} zone...")
        loss, acc, prec, rec = model.evaluate(X_test, y_test, verbose=0)
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        
        print(f"   Final Accuracy:  {acc:.2%}")
        print(f"   Final Precision: {prec:.2%}")
        print(f"   Final Recall:    {rec:.2%}")
        print(f"   Final F1-Score:  {f1:.4f}")
        
        print(f"💾 Saving model and components for {zone_name.upper()} zone...")
        model.save(os.path.join(output_dir, f'weather_model_india_{zone_name}.h5'))
        joblib.dump(scaler, os.path.join(output_dir, f'scaler_india_{zone_name}.pkl'))
        joblib.dump(features, os.path.join(output_dir, f'features_india_{zone_name}.pkl'))

    print("\n\n✅ All ADVANCED regional models for India have been trained successfully!")

if __name__ == "__main__":
    main()

# NASA CODE: 

# #!/usr/bin/env python3
# """
# 🛰️ NASA Weather Prediction - ADVANCED INDIA REGIONAL TRAINING (with REAL NASA Data)
# ====================================================================================
# This script trains deep learning models for climate zones in India using
# real historical data from NASA's MERRA-2 and GPM missions.

# Prerequisites:
# - pip install geopy tensorflow scikit-learn pandas matplotlib joblib
# - pip install xarray netcdf4 h5netcdf
# - A NASA Earthdata account and a configured .netrc file for authentication.

# Creates:
# - A `trained_models_real_data` directory.
# - For each zone: weather_model.h5, scaler.pkl, features.pkl.

# Usage: python train_indian_models_real_data.py
# """

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from datetime import datetime, timedelta
# import warnings
# warnings.filterwarnings('ignore')

# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
# from tensorflow.keras.metrics import Precision, Recall
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, TensorBoard
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.model_selection import train_test_split
# import joblib
# import os
# import time
# from geopy.geocoders import Nominatim
# import xarray as xr

# # --- Configuration ---
# INDIAN_CLIMATE_ZONES = {
#     "north": {
#         "cities": ["Delhi", "Shimla", "Lucknow", "Srinagar", "Jammu", "Chandigarh"],
#         "desc": "Himalayan/Subtropical"
#     },
#     "west_central": {
#         "cities": ["Jaipur", "Mumbai", "Nagpur", "Ahmedabad", "Pune", "Bhopal"],
#         "desc": "Arid/Coastal/Semi-Arid"
#     },
#     "south": {
#         "cities": ["Chennai", "Bangalore", "Hyderabad", "Kochi", "Visakhapatnam"],
#         "desc": "Tropical Wet/Dry"
#     },
#     "east": {
#         "cities": ["Kolkata", "Guwahati", "Patna", "Bhubaneswar", "Ranchi"],
#         "desc": "Humid Subtropical & Monsoon"
#     }
# }

# # --- Model & Data Parameters ---
# LOOK_BACK = 30
# EPOCHS = 100
# BATCH_SIZE = 64
# OUTPUT_DIR = 'trained_models_real_data'

# # --- Date Range for Fetching Real Data ---
# # Fetching many years is slow. 3 years is a good starting point.
# YEARS_OF_DATA_TO_FETCH = 3
# END_DATE = datetime.today()
# START_DATE = END_DATE - timedelta(days=365 * YEARS_OF_DATA_TO_FETCH)

# # --- API and Data Fetching Functions ---

# def fetch_city_coordinates(zones):
#     """Uses Nominatim API (geopy) to fetch latitude and longitude for cities."""
#     print("\n🌍 Fetching city coordinates using Nominatim API...")
#     geolocator = Nominatim(user_agent="nasa_weather_predictor_training_v4")
#     updated_zones = zones.copy()
#     for zone_name, config in updated_zones.items():
#         city_coords = {}
#         city_names = config["cities"]
#         print(f"--- Processing Zone: {zone_name.title()} ---")
#         for city_name in city_names:
#             try:
#                 print(f"   Querying for {city_name}...")
#                 location = geolocator.geocode(f"{city_name}, India")
#                 if location:
#                     city_coords[city_name.lower()] = (location.latitude, location.longitude)
#                     print(f"      ✅ Found: ({location.latitude:.2f}, {location.longitude:.2f})")
#                 else:
#                     print(f"      ⚠️ Could not find coordinates for {city_name}.")
#                 time.sleep(1)
#             except Exception as e:
#                 print(f"      ❌ Error fetching for {city_name}: {e}")
#         updated_zones[zone_name]["cities"] = city_coords
#     print("\n✅ All city coordinates fetched successfully.\n")
#     return updated_zones

# def fetch_real_nasa_data(latitude, longitude, start_date, end_date):
#     """Fetches real MERRA-2 and GPM data for a specific lat/lon coordinate and time range."""
#     print(f"🛰️ Fetching real NASA data for ({latitude:.2f}, {longitude:.2f}) from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")
#     base_merra_url = 'https://goldsmr4.gesdisc.eosdis.nasa.gov/opendap/hyrax/MERRA2/M2T1NXSLV.5.12.4/'
#     base_gpm_url = 'https://gpm1.gesdisc.eosdis.nasa.gov/opendap/hyrax/GPM_L3/GPM_3IMERGDL.07/'

#     date_range = pd.date_range(start=start_date, end=end_date, freq='D')
#     all_daily_data = []

#     for date in date_range:
#         try:
#             merra_url = f"{base_merra_url}{date.year}/{date.month:02d}/MERRA2_400.tavg1_2d_slv_Nx.{date.strftime('%Y%m%d')}.nc4"
#             gpm_url = f"{base_gpm_url}{date.year}/{date.month:02d}/3B-DAY-L.MS.MRG.3IMERG.{date.strftime('%Y%m%d')}-S000000-E235959.V07.nc4"

#             with xr.open_dataset(merra_url) as ds_merra, xr.open_dataset(gpm_url) as ds_gpm:
#                 merra_point = ds_merra.sel(lat=latitude, lon=longitude, method='nearest')
#                 gpm_point = ds_gpm.sel(lat=latitude, lon=longitude, method='nearest')

#                 temp_c = merra_point['T2M'].mean().values - 273.15
#                 pressure = merra_point['PS'].mean().values / 100
#                 u_wind = merra_point['U10M'].mean().values
#                 v_wind = merra_point['V10M'].mean().values
#                 wind_speed = np.sqrt(u_wind**2 + v_wind**2)
#                 precipitation = gpm_point['precipitation'].mean().values

#                 all_daily_data.append({
#                     'date': date,
#                     'latitude': latitude,
#                     'longitude': longitude,
#                     'temperature': temp_c,
#                     'pressure': pressure,
#                     'wind_speed': wind_speed,
#                     'precipitation_mm': precipitation
#                 })
#         except Exception as e:
#             # This can happen if a single day's file is missing on the server
#             # print(f"   ⚠️ Could not fetch data for {date.strftime('%Y-%m-%d')}. Skipping.")
#             continue

#     if not all_daily_data:
#         return pd.DataFrame()

#     df = pd.DataFrame(all_daily_data)
#     print(f"✅ Successfully fetched {len(df)} days of real data.")
#     return df

# # --- Data Preparation and Model Building ---

# def prepare_data_for_lstm(df, look_back):
#     """Prepare data sequences for a deep learning LSTM model."""
#     print(f"🔧 Preparing LSTM sequences (look_back={look_back})...")
#     feature_columns = [col for col in df.columns if col not in ['date', 'extreme_weather']]
#     X_raw = df[feature_columns].values
#     y = df['extreme_weather'].values

#     scaler = MinMaxScaler()
#     X_scaled = scaler.fit_transform(X_raw)

#     X_seq, y_seq = [], []
#     for i in range(look_back, len(X_scaled)):
#         X_seq.append(X_scaled[i - look_back:i])
#         y_seq.append(y[i])

#     return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), scaler, feature_columns

# def build_deeper_model(input_shape):
#     """Define and compile a deeper, more powerful LSTM model."""
#     print("🧠 Building Deeper LSTM model...")
#     model = Sequential([
#         LSTM(128, return_sequences=True, input_shape=input_shape), Dropout(0.3), BatchNormalization(),
#         LSTM(64, return_sequences=True), Dropout(0.3), BatchNormalization(),
#         LSTM(32), Dropout(0.3), BatchNormalization(),
#         Dense(64, activation='relu'), Dropout(0.5),
#         Dense(32, activation='relu'), Dropout(0.5),
#         Dense(1, activation='sigmoid')
#     ])
#     lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
#         initial_learning_rate=1e-3, decay_steps=10000, decay_rate=0.9
#     )
#     model.compile(
#         optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
#         loss='binary_crossentropy',
#         metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
#     )
#     return model

# # --- Main Training Loop ---

# def main():
#     """Main function to orchestrate data fetching, processing, and model training."""
#     print("🚀 NASA Weather Prediction - Training on REAL NASA Data 🇮🇳")
#     print("=" * 65)

#     global INDIAN_CLIMATE_ZONES
#     INDIAN_CLIMATE_ZONES = fetch_city_coordinates(INDIAN_CLIMATE_ZONES)

#     if not os.path.exists(OUTPUT_DIR):
#         os.makedirs(OUTPUT_DIR)

#     for zone_name, config in INDIAN_CLIMATE_ZONES.items():
#         print(f"\n\n--- Starting Training for Zone: {zone_name.upper()} ({config['desc']}) ---")

#         # --- NEW: Loop through cities to fetch real data ---
#         all_cities_df = []
#         for city_name, (lat, lon) in config['cities'].items():
#             print(f"\n-- Fetching data for city: {city_name.title()} --")
#             city_df = fetch_real_nasa_data(
#                 latitude=lat,
#                 longitude=lon,
#                 start_date=START_DATE,
#                 end_date=END_DATE
#             )
#             if not city_df.empty:
#                 all_cities_df.append(city_df)

#         if not all_cities_df:
#             print(f"❌ No data could be fetched for zone {zone_name}. Skipping.")
#             continue

#         # --- NEW: Combine data and perform feature engineering ---
#         df_zone = pd.concat(all_cities_df, ignore_index=True).sort_values(by='date').reset_index(drop=True)
#         print(f"\n🔬 Combined dataset for {zone_name.upper()} has {len(df_zone)} total records. Engineering features...")

#         feature_gen_cols = ['temperature', 'pressure', 'wind_speed', 'precipitation_mm']
#         for col in feature_gen_cols:
#             df_zone[f'{col}_change_1d'] = df_zone[col].diff().fillna(0)
#             df_zone[f'{col}_rolling_mean_7d'] = df_zone[col].rolling(7, min_periods=1).mean()
#             df_zone[f'{col}_rolling_std_7d'] = df_zone[col].rolling(7, min_periods=1).std().fillna(0)

#         # --- NEW: Define target variable based on real data thresholds ---
#         df_zone['extreme_weather'] = (
#             (df_zone['temperature'] > 38) |          # Extreme heat
#             (df_zone['wind_speed'] > 15) |           # High winds (approx. 54 km/h)
#             (df_zone['precipitation_mm'] > 50)       # Heavy rainfall
#         ).astype(int)
        
#         df_zone = df_zone.dropna()
#         print(f"✅ Feature engineering complete. Total features: {len(df_zone.columns)}")

#         if len(df_zone) < LOOK_BACK * 2:
#             print("Not enough data to train the model after processing. Skipping zone.")
#             continue

#         # --- Prepare data and train model (logic remains the same) ---
#         X, y, scaler, features = prepare_data_for_lstm(df_zone, look_back=LOOK_BACK)
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False, random_state=42)
#         print(f"   Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

#         model = build_deeper_model((X_train.shape[1], X_train.shape[2]))

#         log_dir = os.path.join("logs", datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{zone_name}")
#         callbacks = [
#             EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
#             ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=7, min_lr=1e-6),
#             TensorBoard(log_dir=log_dir, histogram_freq=1)
#         ]

#         model.fit(
#             X_train, y_train,
#             epochs=EPOCHS,
#             batch_size=BATCH_SIZE,
#             validation_data=(X_test, y_test),
#             callbacks=callbacks,
#             verbose=2
#         )

#         print(f"\n📈 Evaluating model for {zone_name.upper()} zone...")
#         loss, acc, prec, rec = model.evaluate(X_test, y_test, verbose=0)
#         f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
#         print(f"   Final Accuracy:  {acc:.2%}")
#         print(f"   Final Precision: {prec:.2%}")
#         print(f"   Final Recall:    {rec:.2%}")
#         print(f"   Final F1-Score:  {f1:.4f}")

#         print(f"💾 Saving model and components for {zone_name.upper()} zone...")
#         model.save(os.path.join(OUTPUT_DIR, f'weather_model_india_{zone_name}.h5'))
#         joblib.dump(scaler, os.path.join(OUTPUT_DIR, f'scaler_india_{zone_name}.pkl'))
#         joblib.dump(features, os.path.join(OUTPUT_DIR, f'features_india_{zone_name}.pkl'))

#     print("\n\n✅ All regional models for India have been trained successfully on REAL NASA data!")

# if __name__ == "__main__":
#     main()