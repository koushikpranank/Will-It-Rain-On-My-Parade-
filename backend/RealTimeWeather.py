import requests
import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

API_KEY = "6616305ae0e369b75963045ec822e7f3"
ONE_CALL_URL = "https://api.openweathermap.org/data/2.5/onecall"   # ← FIXED endpoint

def format_weather_data(weather_data):
    current = weather_data['current']
    today_daily = weather_data['daily'][0]
    timezone_offset = datetime.timedelta(seconds=weather_data['timezone_offset'])

    sunrise_time = (datetime.datetime.utcfromtimestamp(current['sunrise']) + timezone_offset).strftime('%-I:%M %p')
    sunset_time = (datetime.datetime.utcfromtimestamp(current['sunset']) + timezone_offset).strftime('%-I:%M %p')
    wind_speed_kmh = current['wind_speed'] * 3.6

    formatted_data = {
        "temperature": f"{current['temp']:.1f}°C",
        "description": current['weather'][0]['description'].title(),
        "humidity": f"{current['humidity']} %",
        "windSpeed": f"{wind_speed_kmh:.1f} km/h",
        "uvIndex": current['uvi'],
        "sunrise": sunrise_time,
        "sunset": sunset_time,
        "temperatureTrend": f"{today_daily['temp']['min']:.1f}°C - {today_daily['temp']['max']:.1f}°C",
        "footer": "NASA Space Apps Challenge 2025 | Data provided by NASA Earth Science Division"
    }
    return formatted_data

@app.route('/api/weather', methods=['GET'])
def get_weather():
    lat = request.args.get('lat')
    lon = request.args.get('lon')
    if not lat or not lon:
        return jsonify({"error": "Latitude and longitude query parameters are required."}), 400

    params = {
        'lat': lat,
        'lon': lon,
        'appid': API_KEY,
        'units': 'metric',
        'exclude': 'minutely,hourly,alerts'
    }

    try:
        response = requests.get(ONE_CALL_URL, params=params)
        response.raise_for_status()
        weather_data = response.json()

        structured_response = format_weather_data(weather_data)
        return jsonify(structured_response)

    except requests.exceptions.HTTPError as http_err:
        if response.status_code == 401:
            return jsonify({"error": "Invalid API key provided."}), 401
        return jsonify({"error": f"An HTTP error occurred: {http_err}"}), response.status_code
    except requests.exceptions.RequestException as req_err:
        return jsonify({"error": f"A network error occurred: {req_err}"}), 500
    except (KeyError, IndexError) as e:
        return jsonify({"error": f"Could not parse weather data from API response. Error: {e}"}), 500
    except Exception as e:
        return jsonify({"error": f"An unexpected error occurred: {e}"}), 500

if __name__ == '__main__':
    print("Starting Flask weather API server on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
