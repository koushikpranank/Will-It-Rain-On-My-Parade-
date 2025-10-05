import React, { useState, useEffect, useRef, useMemo } from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler,
} from "chart.js";
import { Line } from "react-chartjs-2";

// --- Setup ---
ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler
);

// --- Utility Functions ---
function formatDate(dateStr) {
  const d = new Date(dateStr);
  const userTimezoneOffset = d.getTimezoneOffset() * 60000;
  return new Date(d.getTime() + userTimezoneOffset).toLocaleDateString(
    undefined,
    { year: "numeric", month: "long", day: "numeric" }
  );
}

// --- Reusable Components ---

const ThemeToggle = ({ isDarkMode, setIsDarkMode }) => (
  <button
    onClick={() => setIsDarkMode(!isDarkMode)}
    className="p-2 rounded-full text-slate-500 dark:text-yellow-400 hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors"
  >
    {isDarkMode ? (
      <svg
        xmlns="http://www.w3.org/2000/svg"
        className="h-6 w-6"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
      >
        {" "}
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth={2}
          d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z"
        />{" "}
      </svg>
    ) : (
      <svg
        xmlns="http://www.w3.org/2000/svg"
        className="h-6 w-6"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
      >
        {" "}
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth={2}
          d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z"
        />{" "}
      </svg>
    )}
  </button>
);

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
      const map = window.L.map(mapRef.current, { zoomControl: false }).setView(
        [20, 0],
        2
      );
      tileLayerInstance.current = window.L.tileLayer(
        "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        { attribution: "&copy; OpenStreetMap" }
      ).addTo(map);
      map.on("click", (e) => onSelect(e.latlng));
      mapInstance.current = map;
    }
  }, [mapReady, onSelect]);

  useEffect(() => {
    if (tileLayerInstance.current) {
      const darkUrl =
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
      const lightUrl = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
      tileLayerInstance.current.setUrl(isDarkMode ? darkUrl : lightUrl);
    }
  }, [isDarkMode]);

  useEffect(() => {
    if (mapInstance.current && selectedCoords) {
      if (markerInstance.current) {
        markerInstance.current.setLatLng(selectedCoords);
      } else {
        markerInstance.current = window.L.circleMarker(selectedCoords, {
          radius: 8,
          color: isDarkMode ? "#60a5fa" : "#2563eb",
          fillColor: isDarkMode ? "#60a5fa" : "#2563eb",
          fillOpacity: 0.8,
        }).addTo(mapInstance.current);
      }
      mapInstance.current.setView(selectedCoords, 5);
    }
  }, [selectedCoords, isDarkMode]);

  return <div ref={mapRef} className="h-full w-full rounded-xl" />;
}

const Header = ({ isDarkMode, setIsDarkMode, route }) => {
  const getLinkClass = (path) => {
    return route === path
      ? "bg-slate-200 dark:bg-slate-700 text-slate-900 dark:text-white"
      : "text-slate-600 dark:text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-700";
  };

  return (
    <header className="relative mb-10">
      <div className="text-center">
        <h1 className="text-4xl sm:text-5xl font-bold text-slate-900 dark:text-white mb-3 tracking-tight">
          Will It Rain On My Parade?
        </h1>
      </div>
      <nav className="flex justify-center items-center gap-4 mt-4 border-b border-slate-200 dark:border-slate-700 pb-4">
        <a
          href="#/dashboard"
          className={`px-4 py-2 rounded-md font-semibold transition-colors ${getLinkClass(
            "dashboard"
          )}`}
        >
          Dashboard
        </a>
        <a
          href="#/prediction"
          className={`px-4 py-2 rounded-md font-semibold transition-colors ${getLinkClass(
            "prediction"
          )}`}
        >
          Prediction
        </a>
      </nav>
      <div className="absolute top-0 right-0">
        <ThemeToggle isDarkMode={isDarkMode} setIsDarkMode={setIsDarkMode} />
      </div>
    </header>
  );
};

// --- Page Components ---

const Dashboard = ({ setCoords, selectedCoords, isDarkMode }) => {
  const [currentWeather, setCurrentWeather] = useState(null);
  const [hourlyTrend, setHourlyTrend] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const fetchCurrentWeather = async (lat, lon) => {
    setLoading(true);
    setError("");
    setCurrentWeather(null);
    setHourlyTrend(null);
    try {
      const today = new Date().toISOString().slice(0, 10);
      const apiUrl = `http://localhost:5023/api/predict?lat=${lat}&lon=${lon}&date=${today}`;
      const response = await fetch(apiUrl);
      if (!response.ok)
        throw new Error("Failed to fetch data from prediction API.");
      const data = await response.json();

      if (!data.hourly || data.hourly.length === 0) {
        throw new Error("No data returned from API for this location.");
      }

      const currentHour = new Date().getHours();
      const nowData = data.hourly[currentHour];

      const temperature = 15 + nowData.sun * 18 + nowData.rain * -5;
      let condition = "Cloudy";
      if (nowData.rain > 0.4) condition = "Rainy";
      else if (nowData.sun > 0.7) condition = "Sunny";
      else if (nowData.sun > 0.4) condition = "Partly Cloudy";

      setCurrentWeather({
        temperature: temperature.toFixed(1),
        humidity: (40 + nowData.rain * 50).toFixed(0),
        windSpeed: (nowData.wind * 30).toFixed(1),
        uvIndex: (nowData.sun * 9).toFixed(1),
        condition: condition,
        sunrise: "6:15 AM",
        sunset: "6:45 PM",
      });

      const tempTrend = data.hourly.map((h) => 15 + h.sun * 18 + h.rain * -5);
      setHourlyTrend(tempTrend);
    } catch (e) {
      setError(e.message || "An error occurred while fetching weather data.");
    }
    setLoading(false);
  };

  useEffect(() => {
    if (selectedCoords)
      fetchCurrentWeather(selectedCoords.lat, selectedCoords.lng);
  }, [selectedCoords]);

  const chartOptions = useMemo(
    () => ({
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          ticks: { color: isDarkMode ? "#9ca3af" : "#6B7280" },
          grid: { color: isDarkMode ? "#374151" : "#E5E7EB" },
        },
        x: {
          ticks: { color: isDarkMode ? "#9ca3af" : "#6B7280" },
          grid: { display: false },
        },
      },
      plugins: { legend: { display: false } },
    }),
    [isDarkMode]
  );
  const chartData = useMemo(
    () => ({
      labels: Array.from({ length: 24 }, (_, i) => `${i}`),
      datasets: [
        {
          label: "Temperature",
          data: hourlyTrend,
          borderColor: "rgb(59, 130, 246)",
          backgroundColor: "rgba(59, 130, 246, 0.1)",
          fill: true,
          tension: 0.4,
        },
      ],
    }),
    [hourlyTrend]
  );

  const DashboardCard = ({ title, value, unit, icon }) => (
    <div className="bg-slate-100 dark:bg-slate-800 p-4 rounded-xl flex items-center gap-4">
      {" "}
      <div className="text-blue-500 dark:text-blue-400">{icon}</div>{" "}
      <div>
        {" "}
        <p className="text-sm text-slate-500 dark:text-slate-400">
          {title}
        </p>{" "}
        <p className="text-2xl font-bold text-slate-900 dark:text-white">
          {value} <span className="text-lg">{unit}</span>
        </p>{" "}
      </div>{" "}
    </div>
  );
  const MainDisplay = () => (
    <div className="text-center bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg">
      {" "}
      {loading && <p>Fetching Today's Forecast...</p>}{" "}
      {error && <p className="text-red-500">{error}</p>}{" "}
      {currentWeather && (
        <>
          {" "}
          <p className="text-7xl font-bold text-slate-900 dark:text-white">
            {currentWeather.temperature}°C
          </p>{" "}
          <p className="text-xl text-slate-600 dark:text-slate-300">
            {currentWeather.condition}
          </p>{" "}
        </>
      )}{" "}
      {!loading && !error && !currentWeather && (
        <>
          {" "}
          <p className="text-2xl font-bold text-slate-900 dark:text-white">
            Select a Location
          </p>{" "}
          <p className="text-slate-500 dark:text-slate-400">
            Click on the map to see the current weather forecast.
          </p>{" "}
        </>
      )}{" "}
    </div>
  );

  return (
    <main className="grid grid-cols-1 lg:grid-cols-5 gap-8">
      <aside className="lg:col-span-2 space-y-8">
        <div className="bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg h-96">
          <LeafletMap
            onSelect={setCoords}
            selectedCoords={selectedCoords}
            isDarkMode={isDarkMode}
          />
        </div>
        <a
          href="#/prediction"
          className={`w-full flex items-center justify-center py-4 px-6 rounded-xl text-white font-bold text-lg bg-blue-600 hover:bg-blue-700 ${
            !selectedCoords
              ? "bg-slate-400 cursor-not-allowed pointer-events-none"
              : ""
          } transition-all duration-300 shadow-md`}
        >
          Go to Prediction Engine
        </a>
      </aside>
      <section className="lg:col-span-3 space-y-8">
        <MainDisplay />
        {currentWeather && (
          <>
            <div className="grid grid-cols-2 gap-6">
              <DashboardCard
                title="Humidity"
                value={currentWeather.humidity}
                unit="%"
                icon={
                  <svg
                    xmlns="http://www.w3.org/2000/svg"
                    className="h-8 w-8"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M7 16V6a5 5 0 0110 0v10a5 5 0 11-10 0z"
                    />
                  </svg>
                }
              />
              <DashboardCard
                title="Wind Speed"
                value={currentWeather.windSpeed}
                unit="km/h"
                icon={
                  <svg
                    xmlns="http://www.w3.org/2000/svg"
                    className="h-8 w-8"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"
                    />
                  </svg>
                }
              />
              <DashboardCard
                title="UV Index"
                value={currentWeather.uvIndex}
                unit=""
                icon={
                  <svg
                    xmlns="http://www.w3.org/2000/svg"
                    className="h-8 w-8"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z"
                    />
                  </svg>
                }
              />
              <div className="grid grid-cols-2 gap-4 col-span-2 sm:col-span-1 bg-slate-100 dark:bg-slate-800 p-4 rounded-xl">
                <div className="text-center">
                  {" "}
                  <p className="text-sm text-slate-500 dark:text-slate-400">
                    Sunrise
                  </p>{" "}
                  <p className="font-bold text-slate-900 dark:text-white">
                    {currentWeather.sunrise}
                  </p>{" "}
                </div>
                <div className="text-center">
                  {" "}
                  <p className="text-sm text-slate-500 dark:text-slate-400">
                    Sunset
                  </p>{" "}
                  <p className="font-bold text-slate-900 dark:text-white">
                    {currentWeather.sunset}
                  </p>{" "}
                </div>
              </div>
            </div>
            {hourlyTrend && (
              <div className="bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg">
                <h3 className="text-xl font-bold text-slate-900 dark:text-white mb-4">
                  Today's Temperature Trend (°C)
                </h3>
                <div className="h-64">
                  <Line options={chartOptions} data={chartData} />
                </div>
              </div>
            )}
          </>
        )}
      </section>
    </main>
  );
};

const Prediction = ({ coords, isDarkMode }) => {
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10));
  const [hourly, setHourly] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const predict = async () => {
    if (!coords) {
      setError("Please select a location on the Dashboard map first.");
      return;
    }
    setError("");
    setLoading(true);
    setHourly([]);
    try {
      const apiUrl = `http://localhost:5023/api/predict?lat=${coords.lat}&lon=${coords.lng}&date=${date}`;
      const response = await fetch(apiUrl);

      if (!response.ok) {
        const errorData = await response.json().catch(() => null);
        const errorMessage =
          errorData?.error || `Request failed with status: ${response.status}`;
        throw new Error(errorMessage);
      }
      const data = await response.json();
      if (
        !data.hourly ||
        !Array.isArray(data.hourly) ||
        data.hourly.length === 0
      )
        throw new Error(
          "The API returned no hourly data for the selected date."
        );
      setHourly(data.hourly);
    } catch (e) {
      setError(`Failed to fetch prediction: ${e.message}`);
      setHourly([]);
    }
    setLoading(false);
  };

  const chartLabels = useMemo(
    () =>
      hourly.map((h) =>
        new Date(h.datetime)
          .toLocaleTimeString("en-US", { hour: "numeric", hour12: true })
          .replace(" ", "")
      ),
    [hourly]
  );
  const predictionInsights = useMemo(() => {
    if (hourly.length === 0) return null;
    const maxRain = hourly.reduce(
      (max, h) => (h.rain > max.rain ? h : max),
      hourly[0]
    );
    const maxSun = hourly.reduce(
      (max, h) => (h.sun > max.sun ? h : max),
      hourly[0]
    );
    const maxWind = hourly.reduce(
      (max, h) => (h.wind > max.wind ? h : max),
      hourly[0]
    );
    const maxExtreme = hourly.reduce(
      (max, h) => (h.extreme_weather > max.extreme_weather ? h : max),
      hourly[0]
    );
    const formatTime = (datetime) =>
      new Date(datetime).toLocaleTimeString("en-US", {
        hour: "numeric",
        hour12: true,
      });
    return { maxRain, maxSun, maxWind, maxExtreme, formatTime };
  }, [hourly]);

  const downloadCSV = () => {
    const headers =
      "Time,Rain Chance (%),Sunny Chance (%),Windy Chance (%),Extreme Weather (%)";
    const rows = hourly.map((h, index) =>
      [
        chartLabels[index],
        (h.rain * 100).toFixed(1),
        (h.sun * 100).toFixed(1),
        (h.wind * 100).toFixed(1),
        (h.extreme_weather * 100).toFixed(1),
      ].join(",")
    );
    const csvContent =
      "data:text/csv;charset=utf-8," + [headers, ...rows].join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    const filename = `weather_prediction_${coords?.lat.toFixed(
      2
    )}_${coords?.lng.toFixed(2)}_${date}.csv`;
    link.setAttribute("download", filename);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const chartOptions = useMemo(
    () => ({
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            callback: (value) => `${value}%`,
            color: isDarkMode ? "#9ca3af" : "#6B7280",
          },
          grid: { color: isDarkMode ? "#374151" : "#E5E7EB" },
        },
        x: {
          ticks: { color: isDarkMode ? "#9ca3af" : "#6B7280" },
          grid: { display: false },
        },
      },
      plugins: {
        legend: {
          position: "top",
          labels: {
            color: isDarkMode ? "#e5e7eb" : "#111827",
            font: { size: 14 },
          },
        },
        tooltip: {
          callbacks: {
            label: (context) =>
              `${context.dataset.label}: ${context.parsed.y.toFixed(1)}%`,
          },
        },
      },
      interaction: { intersect: false, mode: "index" },
    }),
    [isDarkMode]
  );
  const chartData = {
    labels: chartLabels,
    datasets: [
      {
        label: "Rain",
        data: hourly.map((h) => h.rain * 100),
        borderColor: "rgb(59, 130, 246)",
        backgroundColor: "rgba(59, 130, 246, 0.1)",
        fill: true,
        tension: 0.4,
      },
      {
        label: "Sun",
        data: hourly.map((h) => h.sun * 100),
        borderColor: "rgb(234, 179, 8)",
        backgroundColor: "rgba(234, 179, 8, 0.1)",
        fill: true,
        tension: 0.4,
      },
      {
        label: "Wind",
        data: hourly.map((h) => h.wind * 100),
        borderColor: "rgb(16, 185, 129)",
        backgroundColor: "rgba(16, 185, 129, 0.1)",
        fill: true,
        tension: 0.4,
      },
      {
        label: "Extreme Weather",
        data: hourly.map((h) => h.extreme_weather * 100),
        borderColor: "rgb(239, 68, 68)",
        backgroundColor: "rgba(239, 68, 68, 0.1)",
        fill: true,
        tension: 0.4,
      },
    ],
  };
  const InsightCard = ({ icon, color, text, value }) => {
    const icons = {
      sun: (
        <svg
          xmlns="http://www.w3.org/2000/svg"
          className="h-6 w-6"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          {" "}
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z"
          />{" "}
        </svg>
      ),
      rain: (
        <svg
          xmlns="http://www.w3.org/2000/svg"
          className="h-6 w-6"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          {" "}
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M3 15a4 4 0 004 4h9a5 5 0 10-.1-9.999 5.002 5.002 0 10-9.78 2.096A4.001 4.001 0 003 15z"
          />{" "}
        </svg>
      ),
      wind: (
        <svg
          xmlns="http://www.w3.org/2000/svg"
          className="h-6 w-6"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          {" "}
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"
          />{" "}
        </svg>
      ),
      extreme: (
        <svg
          xmlns="http://www.w3.org/2000/svg"
          className="h-6 w-6"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          {" "}
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M13 10V3L4 14h7v7l9-11h-7z"
          />{" "}
        </svg>
      ),
    };
    const colors = {
      yellow:
        "bg-yellow-100 dark:bg-yellow-500/20 text-yellow-800 dark:text-yellow-300",
      blue: "bg-blue-100 dark:bg-blue-500/20 text-blue-800 dark:text-blue-300",
      green:
        "bg-green-100 dark:bg-green-500/20 text-green-800 dark:text-green-300",
      red: "bg-red-100 dark:bg-red-500/20 text-red-800 dark:text-red-300 font-semibold",
    };
    return (
      <div
        className={`p-4 rounded-lg flex items-center gap-4 ${colors[color]}`}
      >
        {" "}
        <div className="flex-shrink-0">{icons[icon]}</div>{" "}
        <div className="flex-1">
          {" "}
          <p className="text-xs sm:text-sm">{text}</p>{" "}
          <p className="font-bold text-lg">{value}</p>{" "}
        </div>{" "}
      </div>
    );
  };
  const WeatherActivities = ({ insights }) => {
    const activities = useMemo(() => {
      const dos = [];
      const donts = [];
      if (!insights) return { dos, donts };
      if (insights.maxSun.sun > 0.65)
        dos.push({ text: "Great day for a picnic or walk", emoji: "🥪" });
      if (insights.maxSun.sun > 0.5 && insights.maxRain.rain < 0.3)
        dos.push({ text: "Good for outdoor sports", emoji: "⚽" });
      if (insights.maxWind.wind > 0.4)
        dos.push({ text: "Perfect for flying a kite", emoji: "🪁" });
      if (insights.maxRain.rain < 0.2)
        dos.push({ text: "Good time to dry clothes outside", emoji: "🧺" });
      if (insights.maxRain.rain > 0.4)
        donts.push({ text: "Avoid outdoor events", emoji: "🎪" });
      if (insights.maxRain.rain > 0.5)
        donts.push({ text: "Probably not a good beach day", emoji: "🏖️" });
      if (insights.maxExtreme.extreme_weather > 0.6)
        donts.push({ text: "Stay indoors and be safe", emoji: "🏡" });
      if (insights.maxWind.wind > 0.6)
        donts.push({
          text: "Be careful with loose items outside",
          emoji: "🧢",
        });
      return { dos, donts };
    }, [insights]);
    if (activities.dos.length === 0 && activities.donts.length === 0)
      return null;
    return (
      <div>
        {" "}
        <h4 className="text-xl font-semibold mb-4 text-slate-900 dark:text-white">
          Activity Suggestions
        </h4>{" "}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {" "}
          <div className="bg-green-50 dark:bg-green-500/10 p-4 rounded-lg">
            {" "}
            <h5 className="font-bold text-lg mb-2 text-green-800 dark:text-green-300 flex items-center gap-2">
              {" "}
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="h-6 w-6"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
              >
                {" "}
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M5 13l4 4L19 7"
                />{" "}
              </svg>{" "}
              Good for...{" "}
            </h5>{" "}
            <ul className="space-y-2 text-green-700 dark:text-green-300/90">
              {" "}
              {activities.dos.length > 0 ? (
                activities.dos.map((act) => (
                  <li key={act.text} className="flex items-center gap-2">
                    {" "}
                    {act.emoji} {act.text}{" "}
                  </li>
                ))
              ) : (
                <li className="opacity-70">No specific suggestions.</li>
              )}{" "}
            </ul>{" "}
          </div>{" "}
          <div className="bg-red-50 dark:bg-red-500/10 p-4 rounded-lg">
            {" "}
            <h5 className="font-bold text-lg mb-2 text-red-800 dark:text-red-300 flex items-center gap-2">
              {" "}
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="h-6 w-6"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
              >
                {" "}
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M6 18L18 6M6 6l12 12"
                />{" "}
              </svg>{" "}
              Maybe avoid...{" "}
            </h5>{" "}
            <ul className="space-y-2 text-red-700 dark:text-red-300/90">
              {" "}
              {activities.donts.length > 0 ? (
                activities.donts.map((act) => (
                  <li key={act.text} className="flex items-center gap-2">
                    {" "}
                    {act.emoji} {act.text}{" "}
                  </li>
                ))
              ) : (
                <li className="opacity-70">Conditions look good!</li>
              )}{" "}
            </ul>{" "}
          </div>{" "}
        </div>{" "}
      </div>
    );
  };

  return (
    <main className="grid grid-cols-1 lg:grid-cols-5 gap-8">
      <aside className="lg:col-span-2 space-y-8">
        <div className="bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg">
          <div className="text-center">
            <p className="font-semibold text-slate-800 dark:text-slate-200">
              Selected Location
            </p>
            {coords ? (
              <p className="text-lg font-bold text-slate-900 dark:text-white">
                Lat: {coords.lat.toFixed(4)}, Lon: {coords.lng.toFixed(4)}
              </p>
            ) : (
              <p className="text-slate-500 dark:text-slate-400">
                Go to Dashboard to select a location.
              </p>
            )}
          </div>
        </div>
        <div className="bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg">
          <label
            htmlFor="date-input"
            className="block text-2xl font-bold mb-4 text-slate-900 dark:text-white"
          >
            Select Date
          </label>
          <input
            id="date-input"
            type="date"
            className="w-full p-3 border border-slate-300 dark:border-slate-600 rounded-lg text-lg bg-white dark:bg-slate-700 text-slate-800 dark:text-slate-200"
            value={date}
            onChange={(e) => setDate(e.target.value)}
          />
        </div>
        <button
          onClick={predict}
          disabled={!coords || loading}
          className="w-full flex items-center justify-center py-4 px-6 rounded-xl text-white font-bold text-lg bg-blue-600 hover:bg-blue-700 disabled:bg-slate-400"
        >
          {loading ? "Analyzing..." : "Get Weather Prediction"}
        </button>
      </aside>
      <section className="lg:col-span-3 bg-white dark:bg-slate-800 p-6 rounded-2xl shadow-lg">
        {error && (
          <div className="flex flex-col items-center justify-center h-full bg-red-50 dark:bg-red-900/20 text-red-700 dark:text-red-400 p-6 rounded-xl">
            {" "}
            <h3 className="text-2xl font-bold mb-2">An Error Occurred</h3>{" "}
            <p className="text-center">{error}</p>{" "}
          </div>
        )}
        {!error && loading && (
          <div className="flex flex-col items-center justify-center h-full">
            {" "}
            <h3 className="text-xl font-semibold text-slate-700 dark:text-slate-300">
              {" "}
              Fetching Predictions...{" "}
            </h3>{" "}
          </div>
        )}
        {!error && !loading && hourly.length === 0 && (
          <div className="text-slate-700 dark:text-slate-300 p-4">
            {" "}
            <h3 className="text-2xl font-bold">Prediction Engine</h3>{" "}
            <p>
              Select a date and click "Get Weather Prediction" to see the
              forecast. If you haven't selected a location, please go back to
              the Dashboard.
            </p>{" "}
          </div>
        )}
        {hourly.length > 0 && (
          <div className="space-y-10">
            <h3 className="text-3xl font-bold text-slate-900 dark:text-white">
              Forecast for {formatDate(date)}
            </h3>
            {predictionInsights && (
              <>
                <div>
                  <h4 className="text-xl font-semibold mb-4 text-slate-900 dark:text-white">
                    Key Insights
                  </h4>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
                    <InsightCard
                      icon="sun"
                      color="yellow"
                      text={`Sunniest conditions around ${predictionInsights.formatTime(
                        predictionInsights.maxSun.datetime
                      )}`}
                      value={`${(predictionInsights.maxSun.sun * 100).toFixed(
                        0
                      )}%`}
                    />
                    <InsightCard
                      icon="rain"
                      color="blue"
                      text={`Highest chance of rain is at ${predictionInsights.formatTime(
                        predictionInsights.maxRain.datetime
                      )}`}
                      value={`${(predictionInsights.maxRain.rain * 100).toFixed(
                        0
                      )}%`}
                    />
                    <InsightCard
                      icon="wind"
                      color="green"
                      text={`Peak wind probability occurs at ${predictionInsights.formatTime(
                        predictionInsights.maxWind.datetime
                      )}`}
                      value={`${(predictionInsights.maxWind.wind * 100).toFixed(
                        0
                      )}%`}
                    />
                    {predictionInsights.maxExtreme.extreme_weather > 0.6 && (
                      <div className="md:col-span-2">
                        {" "}
                        <InsightCard
                          icon="extreme"
                          color="red"
                          text={`High likelihood of extreme weather around ${predictionInsights.formatTime(
                            predictionInsights.maxExtreme.datetime
                          )}`}
                          value={`${(
                            predictionInsights.maxExtreme.extreme_weather * 100
                          ).toFixed(0)}%`}
                        />{" "}
                      </div>
                    )}
                  </div>
                </div>
                <WeatherActivities insights={predictionInsights} />
              </>
            )}
            <div>
              <h4 className="text-xl font-semibold mb-4 text-slate-900 dark:text-white">
                Probability Trends
              </h4>
              <div className="h-96 w-full">
                {" "}
                <Line options={chartOptions} data={chartData} />{" "}
              </div>
            </div>
            <div>
              <div className="flex justify-between items-center gap-4 mb-4">
                <h4 className="text-xl font-semibold text-slate-900 dark:text-white">
                  Hourly Data
                </h4>
                <button
                  onClick={downloadCSV}
                  className="flex items-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-green-600 rounded-lg hover:bg-green-700"
                >
                  {" "}
                  Download CSV{" "}
                </button>
              </div>
              <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700">
                <table className="min-w-full divide-y divide-slate-200 dark:divide-slate-700 text-sm">
                  <thead className="bg-slate-100 dark:bg-slate-700/50">
                    <tr className="text-left font-semibold text-slate-600 dark:text-slate-300">
                      <th className="px-4 py-3">Time</th>
                      <th className="px-4 py-3">Rain</th>
                      <th className="px-4 py-3">Sun</th>
                      <th className="px-4 py-3">Wind</th>
                      <th className="px-4 py-3">Extreme</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-700">
                    {hourly.map((h, index) => (
                      <tr
                        key={index}
                        className="hover:bg-slate-50 dark:hover:bg-slate-700/50"
                      >
                        <td className="px-4 py-3 whitespace-nowrap font-medium text-slate-800 dark:text-slate-200">
                          {chartLabels[index]}
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap text-blue-600 dark:text-blue-400">
                          {(h.rain * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap text-yellow-600 dark:text-yellow-400">
                          {(h.sun * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap text-green-600 dark:text-green-400">
                          {(h.wind * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap text-red-600 dark:text-red-400 font-bold">
                          {(h.extreme_weather * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>
    </main>
  );
};

// --- Main App Component (Router) ---
export default function App() {
  const [route, setRoute] = useState(
    window.location.hash.substr(2) || "dashboard"
  );
  const [coords, setCoords] = useState(null);
  const [isDarkMode, setIsDarkMode] = useState(false);

  useEffect(() => {
    const handleHashChange = () => {
      setRoute(window.location.hash.substr(2) || "dashboard");
    };
    window.addEventListener("hashchange", handleHashChange);

    if (!window.location.hash) {
      window.location.hash = "#/dashboard";
    }

    handleHashChange();
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  useEffect(() => {
    if (isDarkMode) document.documentElement.classList.add("dark");
    else document.documentElement.classList.remove("dark");
  }, [isDarkMode]);

  const renderPage = () => {
    switch (route) {
      case "prediction":
        return <Prediction coords={coords} isDarkMode={isDarkMode} />;
      case "dashboard":
      default:
        return (
          <Dashboard
            setCoords={setCoords}
            selectedCoords={coords}
            isDarkMode={isDarkMode}
          />
        );
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-900 text-slate-800 dark:text-slate-200 font-sans p-4 sm:p-6 lg:p-8 transition-colors duration-300">
      <div className="max-w-7xl mx-auto">
        <Header
          isDarkMode={isDarkMode}
          setIsDarkMode={setIsDarkMode}
          route={route}
        />

        {renderPage()}

        <footer className="mt-12 text-center text-sm text-slate-500 dark:text-slate-400">
          <p>
            NASA Space Apps Challenge 2025 | Data provided by NASA Earth Science
            Division
          </p>
        </footer>
      </div>
    </div>
  );
}
