import pickle
from flask import Flask, jsonify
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

API_KEY = os.getenv("THINGSPEAK_API_KEY")
if not API_KEY:
    raise ValueError("ThingSpeak API key is not set in the .env file.")
API_URL = f'https://api.thingspeak.com/channels/2197556/feeds.json?api_key={API_KEY}&results=2000'

try:
    client = MongoClient(uri, server_api=ServerApi('1'))
    client.admin.command('ping')
    db = client['predict_npk']
    thingspeak_collection = db['thingspeak']
    nasa_collection = db['nasa']
    gee_collection = db['gee']
except Exception as e:
    print(f"MongoDB connection failed: {e}")
    exit()

def parse_thingspeak_fields(feed):
    parsed_data = {}
    field1_str = feed.get("field1", "").strip()

    if "/" in field1_str:
        raw_values = field1_str.split("/")
        keys = ["n1", "p1", "k1"]
        for i, v in enumerate(raw_values[:3]):
            try:
                parsed_data[keys[i]] = float(v)
            except:
                parsed_data[keys[i]] = 0
        return parsed_data

    try:
        parsed_data["n1"] = float(feed.get("field5", 0))
        parsed_data["p1"] = float(feed.get("field6", 0))
        parsed_data["k1"] = float(feed.get("field7", 0))
    except:
        parsed_data["n1"] = 0
        parsed_data["p1"] = 0
        parsed_data["k1"] = 0

    return parsed_data

def fetch_thingspeak_data():
    try:
        response = requests.get(API_URL)
        response.raise_for_status()
        data = response.json().get('feeds', [])

        if not data:
            return None

        target_date = datetime.datetime.now(pytz.utc) - datetime.timedelta(days=2)

        for feed in reversed(data):
            created_at_str = feed.get('created_at')
            if not created_at_str:
                continue

            feed_time = datetime.datetime.strptime(
                created_at_str, "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=pytz.utc)

            if feed_time <= target_date:
                latest_data = parse_thingspeak_fields(feed)
                latest_data["timestamp"] = feed_time
                thingspeak_collection.insert_one(latest_data)
                return latest_data

        return None

    except requests.exceptions.RequestException as e:
        print(e)
        return None

def fetch_and_store_nasa_data():
    try:
        latest_date = datetime.datetime.utcnow() - datetime.timedelta(days=4)
        date_str = latest_date.strftime('%Y%m%d')

        lat = 31.0741
        lon = 76.0232

        url = (
            f"https://power.larc.nasa.gov/api/temporal/daily/point?"
            f"start={date_str}&end={date_str}&latitude={lat}&longitude={lon}&"
            f"community=re&parameters=T2M,RH2M,PS&format=json"
        )

        response = requests.get(url)
        response.raise_for_status()
        data = response.json()

        parameters = data.get('properties', {}).get('parameter', {})

        new_data = {
            "T2M": parameters.get('T2M', {}).get(date_str, 0),
            "RH2M": parameters.get('RH2M', {}).get(date_str, 0),
            "PS": parameters.get('PS', {}).get(date_str, 0),
            "timestamp": datetime.datetime.utcnow()
        }

        nasa_collection.insert_one(new_data)

    except Exception as e:
        print(e)

def fetch_and_store_gee_data(lat=30.91028, lon=75.81886, radius=10, days_back=30):
    try:
        point = ee.Geometry.Point([lon, lat])
        buffer = point.buffer(radius * 1000)

        end_date = datetime.datetime.utcnow() - datetime.timedelta(days=2)
        start_date = end_date - datetime.timedelta(days=days_back)

        s2 = ee.ImageCollection(sentinel2_collection) \
            .filterBounds(buffer) \
            .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')) \
            .sort('system:time_start', False)

        if s2.size().getInfo() == 0:
            return None

        img = s2.first().divide(10000.0)

        NIR = img.select('B8')
        RED = img.select('B4')
        GREEN = img.select('B3')
        BLUE = img.select('B2')
        RED_EDGE = img.select('B5')
        SWIR1 = img.select('B11')
        SWIR2 = img.select('B12')

        indices_img = img.addBands([
            NIR.subtract(RED).divide(NIR.add(RED)).rename('NDVI'),
            img.expression('2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))',
                {'NIR': NIR, 'RED': RED, 'BLUE': BLUE}).rename('EVI'),
            img.expression('(1/GREEN)-(1/RED_EDGE)',
                {'GREEN': GREEN, 'RED_EDGE': RED_EDGE}).rename('ARI'),
            img.expression('0.5*((SWIR1+SWIR2)-NIR)',
                {'SWIR1': SWIR1, 'SWIR2': SWIR2, 'NIR': NIR}).rename('CAI'),
            NIR.divide(RED_EDGE).subtract(1).rename('CIRE'),
            NIR.divide(SWIR1).rename('DWSI'),
            NIR.divide(GREEN).subtract(1).rename('GCVI'),
            img.expression('((RED_EDGE-RED)-0.2*(RED_EDGE-GREEN))*(RED_EDGE/RED)',
                {'RED_EDGE': RED_EDGE, 'RED': RED, 'GREEN': GREEN}).rename('MCARI')
        ])

        sample = indices_img.sample(region=point, scale=10, numPixels=1).first()
        d = sample.toDictionary().getInfo()

        gee_collection.insert_one({
            "NDVI": d.get("NDVI", 0),
            "EVI": d.get("EVI", 0),
            "ARI": d.get("ARI", 0),
            "CAI": d.get("CAI", 0),
            "CIRE": d.get("CIRE", 0),
            "DWSI": d.get("DWSI", 0),
            "GCVI": d.get("GCVI", 0),
            "MCARI": d.get("MCARI", 0),
            "timestamp": datetime.datetime.utcnow()
        })

    except Exception as e:
        print(e)

@app.route('/')
def home():
    return "Server Running"

@app.route('/predict', methods=['GET'])
def make_prediction():
    try:
        thingspeak_data = thingspeak_collection.find_one(sort=[("timestamp", -1)])
        nasa_data = nasa_collection.find_one(sort=[("timestamp", -1)])
        gee_data = gee_collection.find_one(sort=[("timestamp", -1)])

        if not thingspeak_data or not nasa_data or not gee_data:
            return jsonify({'status': 'Data not available'}), 404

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

        prediction = model.predict(pd.DataFrame([features]))

        return jsonify({
            "N": float(prediction[0][0]),
            "P": float(prediction[0][1]),
            "K": float(prediction[0][2])
        })

    except Exception as e:
        return jsonify({"Error": str(e)}), 500

scheduler = BackgroundScheduler()
scheduler.add_job(fetch_thingspeak_data, 'interval', days=1)
scheduler.add_job(fetch_and_store_nasa_data, 'interval', days=1)
scheduler.add_job(fetch_and_store_gee_data, 'interval', days=1)
scheduler.start()

if __name__ == '__main__':
    fetch_thingspeak_data()
    fetch_and_store_nasa_data()
    fetch_and_store_gee_data()
    app.run(debug=True, host='0.0.0.0', port=5111)
