# NASA Weather Prediction Project

**⚡ 2025 NASA Space Apps Challenge — "Will It Rain On My Parade?"**

An end-to-end solution featuring:
- **Advanced Python ML backend** (Flask + TensorFlow LSTMs) for climate-zone-specific models
- **Interactive React.js frontend** (Leaflet maps, Chart.js charts, Tailwind CSS)

---

## 🔥 Project Overview

This project builds an AI-based weather prediction dashboard that estimates probabilities for:
- Rain
- Sunshine
- Wind
- Extreme weather

across four Indian climate zones:
1. **North India** (Himalayan/Subtropical)
2. **West-Central India** (Arid/Coastal)
3. **South India** (Tropical Wet/Dry)
4. **East India** (Humid Subtropical & Monsoon)

We simulate realistic, feature-rich weather data, train separate LSTM models per region, then serve predictions via a REST API. The React frontend lets users pick a location and date, visualize multi-parameter probabilities, and download results.

---

## 📁 Repository Structure
```
project-root/
│
├── train_indian_models.py      # Data simulation + LSTM training
├── app.py                      # Flask API serving predictions
│
├── src/                        # React frontend
│   ├── App.jsx                 # Main React component with routing
│   ├── Dashboard.jsx           # Dashboard page (map + current weather)
│   ├── Prediction.jsx          # Prediction page (charts + table)
│   └── index.css               # Tailwind imports
│
├── trained_models_advanced/    # Saved models and scalers
├── README.md                   # This documentation file
└── package.json                # Frontend dependencies & scripts
```

---

## 🛠️ Backend (Python + Flask)

### Dependencies
```bash
pip install geopy tensorflow scikit-learn pandas numpy joblib flask flask-cors requests
```

### 1. **Data Simulation & Training** (`train_indian_models.py`)

#### Key Steps:
1. **Fetch city coordinates** via Nominatim API (OpenStreetMap)
2. **Simulate weather** for 10,000 days per zone using mathematical models:
   - Seasonal sine waves
   - Latitude adjustments
   - Noise for realism
3. **Feature engineering**:
   - Rolling means/std (7-day)
   - Day-to-day and 3-day changes
   - Derived features (dew point, UV index)
4. **Prepare LSTM sequences** (`look_back=30` days)
5. **Build & train** deep LSTM model per zone:
   ```python
   model = Sequential([
       LSTM(128, return_sequences=True), Dropout(0.3), BatchNormalization(),
       LSTM(64, return_sequences=True), Dropout(0.3), BatchNormalization(),
       LSTM(32), Dropout(0.3), BatchNormalization(),
       Dense(64,'relu'), Dropout(0.5), Dense(32,'relu'), Dropout(0.5),
       Dense(1,'sigmoid')
   ])
   ```
6. **Callbacks**:
   - EarlyStopping
   - ReduceLROnPlateau
   - TensorBoard logs
7. **Save**:
   - `model.save(...)`
   - `joblib.dump(scaler)`
   - `joblib.dump(feature_columns)`

> **Run**: `python train_indian_models.py`

### 2. **Prediction API** (`app.py`)

#### Endpoint: `/api/predict?lat={lat}&lon={lon}&date={YYYY-MM-DD}`

**How it works**:
1. **Generate** recent 21-day weather data around target date
2. **Scale & modify** features per hour (sinusoidal factors)
3. **Predict** extreme weather probability with LSTM model
4. **Simulate** additional probabilities:
   ```python
   rain  = clamp(0.5 - 0.005*solar + 0.01*(25-temp))
   sun   = clamp(solar/400)
   wind  = clamp(wind_speed/20)
   extreme_weather = model.predict(...)
   ```
5. **Return** JSON:
   ```json
   {
     "hourly": [
       {"datetime":"...","rain":0.12,"sun":0.7,"wind":0.3,"extreme_weather":0.02,"risk":"Low"},...
     ]
   }
   ```

> **Run**: `python app.py` → serves on `http://localhost:5023`

---

## 🌐 Frontend (React + Tailwind)

### Dependencies
```bash
npm install react react-dom react-leaflet leaflet react-chartjs-2 chart.js tailwindcss postcss autoprefixer vite @vitejs/plugin-react
```

### Key Components:

1. **App.jsx** — Main router & layout
2. **Header** — Navigation & theme toggle
3. **LeafletMap** — Interactive map with dark/light tiles
4. **Dashboard** — Current weather summary & temperature trend line chart
5. **Prediction** — Multi-parameter weather probability charts & data table

### Code Snippets

#### Chart.js Registration & Imports
```jsx
import {
  Chart as ChartJS, CategoryScale, LinearScale, PointElement,
  LineElement, Title, Tooltip, Legend, Filler
} from 'chart.js';
import { Line } from 'react-chartjs-2';
ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, Filler);
```

#### Utility: Format Date
```jsx
function formatDate(dateStr) {
  const d=new Date(dateStr);
  return new Date(d.getTime()+d.getTimezoneOffset()*60000)
    .toLocaleDateString(undefined,{year:'numeric',month:'long',day:'numeric'});
}
```

#### Fetch Predictions
```jsx
const res=await fetch(`/api/predict?lat=${lat}&lon=${lng}&date=${date}`);
const data=await res.json();
setHourly(data.hourly);
```

#### Multi-Line Chart Data
```jsx
const labels=hourly.map(h=>new Date(h.datetime).getHours());
const chartData={labels,datasets:[
  {label:'Rain (%)',data:hourly.map(h=>h.rain*100),backgroundColor:'rgba(59,130,246,0.7)'},
  {label:'Sun (%)',data:hourly.map(h=>h.sun*100),backgroundColor:'rgba(234,179,8,0.7)'},
  {label:'Wind (%)',data:hourly.map(h=>h.wind*100),backgroundColor:'rgba(16,185,129,0.7)'},
  {label:'Extreme (%)',data:hourly.map(h=>h.extreme_weather*100),backgroundColor:'rgba(239,68,68,0.7)'}
]};
```

#### CSV Download
```jsx
const csvRows=[['Time','Rain','Sun','Wind','Extreme'],...hourly.map((h,i)=>[
  labels[i],(h.rain*100).toFixed(1),(h.sun*100).toFixed(1),(h.wind*100).toFixed(1),(h.extreme_weather*100).toFixed(1)
])];
const csvContent='data:text/csv,'+csvRows.map(r=>r.join(',')).join('\n');
// trigger download via anchor element
```

### NPM Scripts & Proxy (`package.json`)
```json
{
  "scripts": {"dev":"vite","build":"vite build"
  },
  "proxy": "http://localhost:5023"
}
```

---

## ✅ Usage Summary

1. **Train Models**: `python train_indian_models.py`
2. **Start API**:  `python app.py` → `http://localhost:5023`
3. **Run Frontend**: `npm run dev` → `http://localhost:3000`
4. **Pick Location & Date** on dashboard, click **Get Weather Prediction**
5. **View Charts & Table**, download CSV

---

## 🎯 Key Takeaways
- **Modular Design**: Separate training, API, and UI
- **Specialized Models**: One LSTM per climate zone
- **User-Friendly**: Interactive map, rich visualizations, CSV export
- **NASA Alignment**: Designed for NASA Space Apps Challenge using NASA data principles

---

## 👥 Team Acknowledgement
This project was built by our 6-member team for the NASA Space Apps Challenge 2025:
- AI/ML Engineer
- Data Engineer
- Backend Developer
- Frontend Developer
- Visualization Specialist
- Integration & Testing Engineer

**Thank you, NASA Earth Science Division, for the challenge and inspiration!**