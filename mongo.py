import pickle
from flask import Flask, jsonify, request
import pandas as pd
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
import requests
import datetime
import ee
from bson import json_util
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
import os
import pytz

load_dotenv()

file_path = 'Final_model_iguess.pkl'
with open(file_path, 'rb') as model_file:
    model = pickle.load(model_file)
    
app = Flask(__name__)

uri = os.getenv("MONGO_URI")
if not uri:
    raise ValueError("MongoDB URI is not set in the .env file.")

service_account = os.getenv("GEE_SERVICE_ACCOUNT")
key_file = os.getenv("GEE_KEY_FILE")
if not service_account or not key_file:
    raise ValueError("GEE credentials are not set in the .env file.")
credentials = ee.ServiceAccountCredentials(service_account, key_file)
ee.Initialize(credentials)
sentinel2_collection = 'COPERNICUS/S2'

# Static URL for the original NASA function
NASA_API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point?start=20240729&end=20240729&latitude=31.0741&longitude=76.0232&community=re&parameters=T2M%2CRH2M%2CPS&format=json&header=true&time-standard=lst"

API_KEY = os.getenv("THINGSPEAK_API_KEY")
if not API_KEY:
    raise ValueError("ThingSpeak API key is not set in the .env file.")
API_URL = f'https://api.thingspeak.com/channels/2197556/feeds.json?api_key={API_KEY}&results=2000'

try:
    client = MongoClient(uri, server_api=ServerApi('1'))
    client.admin.command('ping')
    print("Successfully connected to MongoDB!")
    db = client['predict_npk']
    thingspeak_collection = db['thingspeak']
    nasa_collection = db['nasa']
    gee_collection = db['gee']
except Exception as e:
    print(f"MongoDB connection failed: {e}")
    exit()

PARAMETER_NAMES = [
    "n1", "p1", "k1", 
    "Soil Temperature", "Humidity", "Nutrient Level", "Light Intensity"
]

def fetch_thingspeak_data():
    try:
        response = requests.get(API_URL)
        response.raise_for_status()
        data = response.json().get('feeds', [])

        if not data:
            print("No ThingSpeak data found.")
            return None

        target_date = datetime.datetime.now(pytz.utc) - datetime.timedelta(days=2)

        for feed in reversed(data):
            created_at_str = feed.get('created_at')
            if not created_at_str:
                continue
            feed_time = datetime.datetime.strptime(created_at_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=pytz.utc)

            if feed_time <= target_date:
                field1_str = feed.get('field1', '').strip()
                if field1_str:
                    try:
                        field1_values = [float(value) for value in field1_str.split("/")]
                        latest_thingspeak_data = {PARAMETER_NAMES[i]: field1_values[i] for i in range(len(field1_values))}
                        latest_thingspeak_data["timestamp"] = feed_time

                        print(f"\nFound ThingSpeak Data from on or before {target_date.date()}:")
                        for key, value in latest_thingspeak_data.items():
                            print(f"{key}: {value}")
                        
                        thingspeak_collection.insert_one(latest_thingspeak_data)
                        print("Backdated ThingSpeak data stored in MongoDB.")
                        return latest_thingspeak_data
                    except ValueError:
                        pass
        print(f"No valid ThingSpeak data found from on or before {target_date.date()}.")
        return None

    except requests.exceptions.RequestException as e:
        print(f"ThingSpeak API request failed: {e}")
        return None

def fetch_and_store_nasa_data():
    try:
    
        latest_date = datetime.datetime.now() - datetime.timedelta(days=4)
        date_str = latest_date.strftime('%Y%m%d') 
        
      
        lat = 31.0741
        lon = 76.0232

        dynamic_nasa_url = (
            f"https://power.larc.nasa.gov/api/temporal/daily/point?"
            f"start={date_str}&end={date_str}&latitude={lat}&longitude={lon}&"
            f"community=re&parameters=T2M,RH2M,PS&format=json"
        )

        response = requests.get(dynamic_nasa_url)
        response.raise_for_status() 
        data = response.json()
        

        parameters = data.get('properties', {}).get('parameter', {})
        new_data = {
            "T2M": parameters.get('T2M', {}).get(date_str, 'N/A'),
            "RH2M": parameters.get('RH2M', {}).get(date_str, 'N/A'),
            "PS": parameters.get('PS', {}).get(date_str, 'N/A'),
            "timestamp": datetime.datetime.utcnow()
        }


        latest_db_data = nasa_collection.find_one(sort=[("timestamp", -1)])
        if not latest_db_data or latest_db_data.get('T2M') != new_data.get('T2M'):
            nasa_collection.insert_one(new_data)
            print(f"Latest NASA LaRC data for {date_str} stored in MongoDB: {new_data}")
        else:
            print("No new NASA data to store.")
            
    except requests.exceptions.RequestException as e:
        print(f"NASA API request failed: {e}")
    except Exception as e:
        print(f"An unexpected error occurred in fetch_and_store_nasa_data: {e}")


def fetch_and_store_gee_data(lat=30.91028, lon=75.81886, radius=10, days_back=30):
    try:
        point = ee.Geometry.Point([lon, lat])
        buffer = point.buffer(radius * 1000)

        end_date = datetime.datetime.now() - datetime.timedelta(days=2)
        start_date = end_date - datetime.timedelta(days=days_back)

        s2 = ee.ImageCollection(sentinel2_collection) \
            .filterBounds(buffer) \
            .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')) \
            .sort('system:time_start', False)

        if s2.size().getInfo() == 0:
            print(f"No images found for the date range ending {end_date.date()}.")
            return None

        recent_image = s2.first().divide(10000.0)  

        def add_indices(image):
            NIR = image.select('B8')
            RED = image.select('B4')
            GREEN = image.select('B3')
            BLUE = image.select('B2')
            RED_EDGE = image.select('B5')
            SWIR1 = image.select('B11')
            SWIR2 = image.select('B12')

            indices = {
                'ARI': image.expression('(1 / GREEN) - (1 / RED_EDGE)', {'GREEN': GREEN, 'RED_EDGE': RED_EDGE}).rename('ARI'),
                'CAI': image.expression('0.5 * ((SWIR1 + SWIR2) - NIR)', {'SWIR1': SWIR1, 'SWIR2': SWIR2, 'NIR': NIR}).rename('CAI'),
                'CIRE': NIR.divide(RED_EDGE).subtract(1).rename('CIRE'),
                'DWSI': NIR.divide(SWIR1).rename('DWSI'),
                'EVI': image.expression('2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1.0001))', {'NIR': NIR, 'RED': RED, 'BLUE': BLUE}).rename('EVI'),
                'GCVI': NIR.divide(GREEN).subtract(1).rename('GCVI'),
                'MCARI': image.expression('((RED_EDGE - RED) - 0.2 * (RED_EDGE - GREEN)) * (RED_EDGE / RED)', {'RED_EDGE': RED_EDGE, 'RED': RED, 'GREEN': GREEN}).rename('MCARI'),
                'NDVI': NIR.subtract(RED).divide(NIR.add(RED)).rename('NDVI'),
                'SIPI': image.expression('(NIR - BLUE) / (NIR - RED)', {'NIR': NIR, 'BLUE': BLUE, 'RED': RED}).rename('SIPI')
            }
            return image.addBands(list(indices.values()))

        recent_image_with_indices = add_indices(recent_image)
        sample = recent_image_with_indices.sample(region=point, scale=10, numPixels=1).first()
        indices_dict = sample.toDictionary().getInfo()

        required_indices = {key: indices_dict.get(key, "N/A") for key in ['ARI', 'CAI', 'CIRE', 'DWSI', 'EVI', 'GCVI', 'MCARI', 'NDVI', 'SIPI']}
        required_indices['timestamp'] = datetime.datetime.utcnow()

        gee_collection.insert_one(required_indices)
        print(f"GEE Data for date range ending {end_date.date()} Stored:", required_indices)
    except Exception as e:
        print(f" GEE Fetch Error: {e}")

@app.route('/get_all_data', methods=['GET'])
def get_all_data():
    thingspeak_data = thingspeak_collection.find_one(sort=[("timestamp", -1)])
    nasa_data = nasa_collection.find_one(sort=[("timestamp", -1)])
    gee_data = gee_collection.find_one(sort=[("timestamp", -1)])

    response_data = {
        "ThingSpeak Data": thingspeak_data or "No Data Available",
        "NASA LaRC Data": nasa_data or "No Data Available",
        "GEE Data": gee_data or "No Data Available"
    }

    return json_util.dumps(response_data), 200

def scheduled_fetch_gee_data():
    fetch_and_store_gee_data(30.91028, 75.81886, 10)

scheduler = BackgroundScheduler()
scheduler.add_job(fetch_thingspeak_data, 'interval', days=1)
scheduler.add_job(fetch_and_store_nasa_data, 'interval', days=1)
scheduler.add_job(scheduled_fetch_gee_data, 'interval', days=1)
scheduler.start()

from flask import Response
from bson.json_util import dumps

@app.route('/predict', methods=['GET'])
def make_prediction():
    try:
        thingspeak_data = thingspeak_collection.find_one(sort=[("timestamp", -1)])
        nasa_data = nasa_collection.find_one(sort=[("timestamp", -1)])
        gee_data = gee_collection.find_one(sort=[("timestamp", -1)])
        
        if not thingspeak_data or not nasa_data or not gee_data:
            return jsonify({'status': 'Data not available for prediction'}), 404

        feature_names = [
            'n1', 'p1', 'k1',
            'T2M', 'RH2M', 'PS',
            'NDVI', 'EVI', 'ARI', 'CAI', 'CIRE', 'DWSI', 'GCVI', 'MCARI'
        ]
        
        features = [
            thingspeak_data.get('n1', 0),
            thingspeak_data.get('p1', 0),
            thingspeak_data.get('k1', 0),
            nasa_data.get('T2M', 0),
            nasa_data.get('RH2M', 0),
            nasa_data.get('PS', 0),
            gee_data.get('NDVI', 0),
            gee_data.get('EVI', 0),
            gee_data.get('ARI', 0),
            gee_data.get('CAI', 0),
            gee_data.get('CIRE', 0),
            gee_data.get('DWSI', 0),
            gee_data.get('GCVI', 0),
            gee_data.get('MCARI', 0)
        ]

        feature_data = dict(zip(feature_names, features))
        predict_data = pd.DataFrame([features])
        prediction = model.predict(predict_data)

        npk_prediction = {
            "N": float(prediction[0][0]),
            "P": float(prediction[0][1]),
            "K": float(prediction[0][2])
        }

        return jsonify({
            "Prediction (NPK)": npk_prediction,
            "Input_Features": feature_data
        })
    except Exception as e:
        return jsonify({"Error": str(e)}), 500

if __name__ == '__main__':
    fetch_thingspeak_data()
    fetch_and_store_nasa_data()
    fetch_and_store_gee_data()
    app.run(debug=True, host='0.0.0.0', port=5111)