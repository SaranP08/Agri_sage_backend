import ee
import datetime
import numpy as np
from shapely.geometry import shape
import requests
import json
import os

# Initialize GEE
service_account_json = os.getenv("GEE_SERVICE_ACCOUNT")

if service_account_json:
    creds = ee.ServiceAccountCredentials(
        email=json.loads(service_account_json)["client_email"],
        key_data=service_account_json,
    )
    ee.Initialize(creds, project="erathengine-learning")
else:
    # fallback for local dev
    ee.Authenticate()
    ee.Initialize(project="erathengine-learning")

CROP_DURATION = {
    "rice": 120,
    "maize": 100,
    "soya": 130,
    "default": 120
}

def get_crop_duration(crop: str):
    crop = crop.lower()
    return CROP_DURATION.get(crop, CROP_DURATION["default"])

#soil moisture 

def sentinel1_soil_moisture(start_date, end_date, geom):
    # Load Sentinel-1 GRD
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterDate(start_date, end_date)
          .filterBounds(geom)
          .filter(ee.Filter.eq("instrumentMode", "IW"))  # Interferometric Wide swath
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .select("VV"))

    # Take mean backscatter over crop duration
    vv_dict = s1.mean().reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=geom,
        scale=20,
        maxPixels=1e13
    ).getInfo()  # returns a dictionary

    vv = vv_dict.get("VV", 0.0)  # fallback to 0.0 if key is missing

    # Convert backscatter (dB) to linear scale if value exists
    vv_lin = 10 ** (float(vv) / 10.0) if vv else 0.0

    # Normalize to Relative Soil Moisture
    rsm = (float(vv) + 15) / 15.0 if vv else 0.0
    rsm = max(0.0, min(1.0, rsm))

    return rsm

def fetch_features(geometry: dict,  sowing_date: str, season: str, crop: str):
    """
    Fetch NDVI, LST, Rainfall, Soil Moisture, etc. from GEE
    for a given farm location and sowing-to-harvest period.
    """

    # Parse sowing and harvesting dates
    sowing = datetime.datetime.strptime(sowing_date, "%Y-%m-%d")
    harvest = sowing + datetime.timedelta(days=get_crop_duration(crop))

    start_date = sowing.strftime("%Y-%m-%d")
    end_date = harvest.strftime("%Y-%m-%d")

    # Convert geometry dict -> ee.Geometry
    geom = ee.Geometry.Point(geometry["coordinates"])

   # ------------------- NDVI (Sentinel-2 with cloud masking) -------------------

    def maskS2clouds(image):
        scl = image.select("SCL")
        # Remove cloud, shadow, cirrus, snow/ice
        mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return image.updateMask(mask)

    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(start_date, end_date)
        .filterBounds(geom)
        .map(maskS2clouds)   # apply cloud masking
        .map(lambda img: img.normalizedDifference(["B8", "B4"]).rename("NDVI")))

    # Mean NDVI over the crop period
    ndvi_dict = s2.select("NDVI").mean().reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=geom,
        scale=10,
        maxPixels=1e13
    ).getInfo()  # returns a Python dict

    ndvi = float(ndvi_dict.get("NDVI", 0.0))

    # ------------------- LST (MODIS) -------------------

    lst_col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")  # Landsat 8
               .filterDate(start_date, end_date)
               .filterBounds(geom)
               .select("ST_B10"))

    # Mean LST over time
    lst_dict = lst_col.mean().reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=geom,
        scale=30
    ).getInfo()  # returns a dict

    lst = float(lst_dict.get("ST_B10", 0.0))  # fallback to 0.0 if key missing

    # If not zero, apply scale factor and convert to Celsius
    if lst != 0.0:
        lst = lst * 0.00341802 + 149.0 - 273.15

     # ------------------- Soil Moisture (ESA CCI) -------------------
    soil_moisture = sentinel1_soil_moisture(start_date, end_date, geom)

    lon, lat = geometry["coordinates"]
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        "&daily=precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean,windspeed_10m_mean"
        "&timezone=auto"
    )

    response = requests.get(url).json()

    if "daily" in response:
        daily = response["daily"]
        # Sum rainfall over crop duration
        rainfall = float(np.nansum(daily.get("precipitation_sum", [0])))
        # Mean temperature, RH, windspeed
        temperature = float(np.nanmean(daily.get("temperature_2m_mean", [25])))
        relative_humidity = float(np.nanmean(daily.get("relative_humidity_2m_mean", [70])))
        windspeed = float(np.nanmean(daily.get("windspeed_10m_mean", [2.0])))
    else:
        rainfall, temperature, relative_humidity, windspeed = 0.0, 25.0, 70.0, 2.0

    N, P, K = 150, 80, 63  # later can be fetched from soil DB

    return {
        "ndvi": ndvi,
        "lst": lst,
        "windspeed": windspeed,
        "temperature": temperature,  # proxy for avg temp
        "total_rainfall": rainfall,
        "relative_humidity": relative_humidity,
        "rsm": soil_moisture,
        "N": N, "P": P, "K": K
    }
