# file: utils/gee_time_series_fetcher.py
import ee
import datetime as dt
import numpy as np
import pandas as pd
import requests
import os
import json

# --- Initialize GEE ---
service_account_json = os.getenv("GEE_SERVICE_ACCOUNT")

if service_account_json:
    creds = ee.ServiceAccountCredentials(
        email=json.loads(service_account_json)["client_email"],
        key_data=service_account_json,
    )
    ee.Initialize(creds, project="erarthengine-learning")
else:
    # fallback for local dev
    ee.Authenticate()
    ee.Initialize(project="erathengine-learning")

# --- Index Functions (from your latest code) ---
def maskS2clouds(image):
    scl = image.select("SCL")
    mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    return image.updateMask(mask)

# --- Robust Weather Fetcher ---
def fetch_weather_data(lat, lon, start_date, end_date):
    try:
        base_url = "https://archive-api.open-meteo.com/v1/archive"
        params = {"latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date,
                  "daily": "temperature_2m_mean,precipitation_sum", "timezone": "auto"}
        print(f"Fetching weather data for {lat}, {lon} from {start_date} to {end_date}")
        response = requests.get(base_url, params=params, timeout=20)
        response.raise_for_status()
        data = response.json()
        if "daily" not in data or not data["daily"].get("time"): return None
        return pd.DataFrame(data["daily"])
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Weather API request failed: {e}")
        return None

# --- Main Time Series Pipeline (High-Performance Architecture) ---
def fetch_time_series(geometry: dict, start_date: str, end_date: str):
    if not geometry or "coordinates" not in geometry: 
        print("❌ Invalid geometry")
        return pd.DataFrame()
        
    geom = ee.Geometry.Point(geometry["coordinates"])
    
    start_date_dt = dt.datetime.strptime(start_date, "%Y-%m-%d")
    end_date_dt = dt.datetime.strptime(end_date, "%Y-%m-%d")
    
    hist_start_date = (start_date_dt - pd.DateOffset(years=1)).strftime('%Y-%m-%d')
    hist_end_date = (end_date_dt - pd.DateOffset(years=1)).strftime('%Y-%m-%d')
    
    print(f"\nFetching historical data from {hist_start_date} to {hist_end_date}")
    
    chart_weekly_dates = pd.date_range(start=start_date, end=end_date, freq='7D')
    historical_weekly_dates = pd.date_range(start=hist_start_date, end=hist_end_date, freq='7D')
    ee_weekly_dates = ee.List([d.strftime('%Y-%m-%d') for d in historical_weekly_dates])
    
    # Pre-filter collections for performance
    s2_col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
              .filterBounds(geom)
              .filterDate(hist_start_date, hist_end_date)
              .map(maskS2clouds))
              
    landsat8_col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
                    .filterBounds(geom)
                    .filterDate(hist_start_date, hist_end_date))
                    
    s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
              .filterBounds(geom)
              .filterDate(hist_start_date, hist_end_date)
              .filter(ee.Filter.eq("instrumentMode", "IW"))
              .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")))

    # Your excellent debugging prints, now in the right place (client-side)
    s2_size = s2_col.size().getInfo()
    print(f"Total images found for S2 (NDVI) in date range: {s2_size}")
    landsat_size = landsat8_col.size().getInfo()
    print(f"Total images found for Landsat 8 (LST) in date range: {landsat_size}")
    s1_size = s1_col.size().getInfo()
    print(f"Total images found for S1 (RSM) in date range: {s1_size}")

    # --- Server-side function to calculate all weekly stats safely ---
    def get_weekly_stats(date):
        start = ee.Date(date)
        end = start.advance(7, 'day') # Use a consistent 7-day window
        
        # NDVI
        s2_weekly = s2_col.filterDate(start, end)
        ndvi_img = ee.Image(ee.Algorithms.If(
            s2_weekly.size().gt(0),
            s2_weekly.mean().normalizedDifference(["B8", "B4"]),
            ee.Image().float()
        )).rename('ndvi')
        
        # LST
        landsat_weekly = landsat8_col.filterDate(start, end)
        lst_img = ee.Image(ee.Algorithms.If(
            landsat_weekly.size().gt(0),
            landsat_weekly.mean().select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15),
            ee.Image().float()
        )).rename('lst')
        
        # RSM
        s1_weekly = s1_col.filterDate(start, end)
        rsm_img = ee.Image(ee.Algorithms.If(
            s1_weekly.size().gt(0),
            s1_weekly.mean().select("VV").add(15).divide(15.0).clamp(0, 1),
            ee.Image().float()
        )).rename('rsm')

        combined_image = ee.Image.cat([ndvi_img, lst_img, rsm_img])
        stats = combined_image.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=geom, scale=30, maxPixels=1e9
        )
        return ee.Feature(None, stats).set('date', start.format('YYYY-MM-dd'))

    # Execute GEE processing with a single efficient call
    feature_collection = ee.FeatureCollection(ee_weekly_dates.map(get_weekly_stats))
    gee_results = feature_collection.getInfo()['features']
    
    # Process GEE results into a DataFrame
    gee_df = pd.DataFrame([f['properties'] for f in gee_results])

    # Weather
    lon, lat = geometry["coordinates"]
    weather_df = fetch_weather_data(lat, lon, hist_start_date, hist_end_date)
    rainfall_weekly, temp_weekly = [np.nan] * len(historical_weekly_dates), [np.nan] * len(historical_weekly_dates)

    if weather_df is not None and not weather_df.empty:
        weather_df['time'] = pd.to_datetime(weather_df['time'])
        for i, week_start in enumerate(historical_weekly_dates):
            week_end = week_start + pd.Timedelta(days=7)
            mask = (weather_df['time'] >= week_start) & (weather_df['time'] < week_end)
            weekly_data = weather_df.loc[mask]
            temp_weekly[i] = np.nanmean(weekly_data['temperature_2m_mean'])
            rainfall_weekly[i] = np.nansum(weekly_data['precipitation_sum'])
    
    # Combine into a single DataFrame
    df = pd.DataFrame({
        "date": historical_weekly_dates,
        "ndvi": gee_df['ndvi'] if 'ndvi' in gee_df else np.nan,
        "lst": gee_df['lst'] if 'lst' in gee_df else np.nan,
        "rsm": gee_df['rsm'] if 'rsm' in gee_df else np.nan,
        "rainfall": rainfall_weekly,
        "temperature": temp_weekly
    })

    # Apply your interpolation logic to fill gaps
    numeric_cols = ['ndvi', 'lst', 'rsm', 'rainfall', 'temperature']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce') # Ensure numeric type
        df[col] = df[col].interpolate(method='linear', limit_direction='both')
    
    # Set the future dates for the chart labels
    df['date'] = chart_weekly_dates.strftime('%Y-%m-%d')
    
    # Final cleanup for JSON compatibility
    df = df.replace({np.nan: None})
    return df