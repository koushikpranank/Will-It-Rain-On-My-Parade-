import React, { useState, useEffect, useRef } from 'react';

// --- Reusable Components ---
function LeafletMap({ onSelect, selectedCoords, isDarkMode }) {
  const mapRef = useRef(null);
  const mapInstance = useRef(null);
  const markerInstance = useRef(null);
  const tileLayerInstance = useRef(null);
  const [mapReady, setMapReady] = useState(false);

  useEffect(() => {
    const leafletCss = document.createElement("link");
    leafletCss.rel = "stylesheet";
    leafletCss.href = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
    document.head.appendChild(leafletCss);
    const leafletScript = document.createElement("script");
    leafletScript.src = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";
    document.body.appendChild(leafletScript);
    leafletScript.onload = () => setMapReady(true);
    return () => {
      document.head.removeChild(leafletCss);
      document.body.removeChild(leafletScript);
    };
  }, []);

  useEffect(() => {
    if (mapReady && mapRef.current && !mapInstance.current) {
      const map = window.L.map(mapRef.current, { zoomControl: false }).setView([20, 0], 2);
      tileLayerInstance.current = window.L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "&copy; OpenStreetMap" }).addTo(map);
      map.on("click", (e) => onSelect(e.latlng));
      mapInstance.current = map;
    }
  }, [mapReady, onSelect]);

  useEffect(() => {
    if (tileLayerInstance.current) {
      const darkUrl = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
      const lightUrl = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
      tileLayerInstance.current.setUrl(isDarkMode ? darkUrl : lightUrl);
    }
  }, [isDarkMode]);

  useEffect(() => {
    if (mapInstance.current && selectedCoords) {
      if (markerInstance.current) {
        markerInstance.current.setLatLng(selectedCoords);
      } else {
        markerInstance.current = window.L.circleMarker(selectedCoords, { radius: 8, color: isDarkMode ? "#60a5fa" : "#2563eb", fillColor: isDarkMode ? "#60a5fa" : "#2563eb", fillOpacity: 0.8 }).addTo(mapInstance.current);
      }
      mapInstance.current.setView(selectedCoords, 5);
    }
  }, [selectedCoords, isDarkMode]);

  return <div ref={mapRef} className="h-full w-full rounded-xl" />;
}

const DashboardCard = ({ title, value, unit, icon }) => (
    <div className="bg-slate-100 dark:bg-slate-800 p-4 rounded-xl flex items-center gap-4">
        <div className="text-blue-500 dark:text-blue-400">{icon}</div>
        <div>
            <p className="text-sm text-slate-500 dark:text-slate-400">{title}</p>
            <p className="text-2xl font-bold text-slate-900 dark:text-white">{value} <span className="text-lg">{unit}</span></p>
        </div>
    </div>
);
    
const MainDisplay = ({ currentWeather, loading, error }) => (
    <div className="text-center bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg">
        {loading && <p>Loading current weather...</p>}
        {error && <p className="text-red-500">{error}</p>}
        {currentWeather && (
            <>
                <p className="text-7xl font-bold text-slate-900 dark:text-white">{currentWeather.temperature}°C</p>
                <p className="text-xl text-slate-600 dark:text-slate-300">{currentWeather.condition}</p>
            </>
        )}
        {!loading && !error && !currentWeather && (
            <>
             <p className="text-2xl font-bold text-slate-900 dark:text-white">Select a Location</p>
             <p className="text-slate-500 dark:text-slate-400">Click on the map to see the current weather.</p>
            </>
        )}
    </div>
);

// --- Dashboard Page Component ---
export default function Dashboard({ setCoords, selectedCoords, isDarkMode, onNavigate }) {
    const [currentWeather, setCurrentWeather] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState('');

    const fetchCurrentWeather = async (lat, lon) => {
        setLoading(true);
        setError('');
        setCurrentWeather(null);
        try {
            // This simulates a call to a real-time NASA API like POWER
            await new Promise(resolve => setTimeout(resolve, 1000));
            
            // Generate realistic simulated data based on location
            const temp = 25 - (lat * 0.5) + Math.random() * 5;
            const humidity = 50 + (lat * 0.2) + Math.random() * 10;
            const wind = 5 + Math.random() * 10;
            const uv = Math.max(0, 8 - (Math.abs(lat) / 10) + (Math.random() - 0.5) * 2);

            if (lat === 0 && lon === 0) throw new Error("Could not retrieve data for this location.");

            setCurrentWeather({
                temperature: temp.toFixed(1),
                humidity: humidity.toFixed(0),
                windSpeed: wind.toFixed(1),
                uvIndex: uv.toFixed(1),
                condition: temp > 28 ? "Sunny" : (temp < 15 ? "Cool" : "Partly Cloudy"),
                sunrise: "6:15 AM",
                sunset: "6:45 PM"
            });
        } catch(e) {
            setError(e.message);
        }
        setLoading(false);
    };

    useEffect(() => {
        if (selectedCoords) {
            fetchCurrentWeather(selectedCoords.lat, selectedCoords.lng);
        }
    }, [selectedCoords]);

    return (
        <main className="grid grid-cols-1 lg:grid-cols-5 gap-8">
            <aside className="lg:col-span-2 space-y-8">
                <div className="bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg h-96">
                    <LeafletMap onSelect={setCoords} selectedCoords={selectedCoords} isDarkMode={isDarkMode} />
                </div>
                <button onClick={onNavigate} disabled={!selectedCoords} className="w-full flex items-center justify-center py-4 px-6 rounded-xl text-white font-bold text-lg bg-blue-600 hover:bg-blue-700 disabled:bg-slate-400 disabled:cursor-not-allowed transition-all duration-300 shadow-md">
                    Go to Prediction Engine
                </button>
            </aside>
            <section className="lg:col-span-3 space-y-8">
                <MainDisplay currentWeather={currentWeather} loading={loading} error={error} />
                {currentWeather && (
                    <div className="grid grid-cols-2 gap-6">
                        <DashboardCard title="Humidity" value={currentWeather.humidity} unit="%" icon={<svg xmlns="http://www.w3.org/2000/svg" className="h-8 w-8" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16V6a5 5 0 0110 0v10a5 5 0 11-10 0z" /></svg>} />
                        <DashboardCard title="Wind Speed" value={currentWeather.windSpeed} unit="km/h" icon={<svg xmlns="http://www.w3.org/2000/svg" className="h-8 w-8" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" /></svg>} />
                        <DashboardCard title="UV Index" value={currentWeather.uvIndex} unit="" icon={<svg xmlns="http://www.w3.org/2000/svg" className="h-8 w-8" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z" /></svg>} />
                        <div className="grid grid-cols-2 gap-4 col-span-2 sm:col-span-1 bg-slate-100 dark:bg-slate-800 p-4 rounded-xl">
                           <div className="text-center"> <p className="text-sm text-slate-500 dark:text-slate-400">Sunrise</p> <p className="font-bold text-slate-900 dark:text-white">{currentWeather.sunrise}</p> </div>
                           <div className="text-center"> <p className="text-sm text-slate-500 dark:text-slate-400">Sunset</p> <p className="font-bold text-slate-900 dark:text-white">{currentWeather.sunset}</p> </div>
                        </div>
                    </div>
                )}
            </section>
        </main>
    );
};

