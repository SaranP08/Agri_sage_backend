import numpy as np
from utils.model_loader import load_encoder, load_scaler, load_model
from utils.gee_fetcher import fetch_features, get_crop_duration
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

def safe_label_transform(le, value):
    if value in le.classes_:
        return le.transform([value])[0]
    else:
        le_classes = list(le.classes_)
        le_classes.append(value)
        le.classes_ = np.array(le_classes)
        return le.transform([value])[0]
    
def get_last_year_season_window(sowing_date: str, duration_days: int):
    """
    Given a sowing date and crop duration, return the same season window
    but exactly one year earlier.
    """
    sowing_dt = datetime.strptime(sowing_date, "%Y-%m-%d")
    harvest_dt = sowing_dt + timedelta(days=duration_days)

    hist_sowing = sowing_dt.replace(year=sowing_dt.year - 1)
    hist_harvest = harvest_dt.replace(year=harvest_dt.year - 1)

    return {
        "current_sowing": sowing_dt.strftime("%Y-%m-%d"),
        "current_harvest": harvest_dt.strftime("%Y-%m-%d"),
        "historical_sowing": hist_sowing.strftime("%Y-%m-%d"),
        "historical_harvest": hist_harvest.strftime("%Y-%m-%d"),
    }

def fetch_features_only(year: int, season: str, crop: str, geometry: dict, sowing_date: str, duration_days: int = 120):
    """
    Fetch only the features (NDVI, LST, rainfall, RSM, etc.) for a farm location
    using last year's seasonal window, without predicting yield.
    """
    # Get historical season window
    window = get_last_year_season_window(sowing_date, duration_days)
    print(f"\n[INFO] Using last year's season window for features:")
    print(window)

    # Fetch features from GEE for historical season
    features = fetch_features(geometry, window["historical_sowing"], season, crop)

    print("\n[INFO] Features fetched from GEE:")
    for k, v in features.items():
        print(f"   {k}: {v}")

    return {
        "parameters": features,
        "window": window
    }


def run_pipeline(year: int, season: str, crop: str, geometry: dict, sowing_date: str, duration_days: int = 120):
    """
    Runs full pipeline:
      - Use last year's seasonal window for feature extraction
      - Fetch remote sensing + climate data from GEE
      - Preprocess
      - Predict yield
    Args:
        year: cropping year
        season: crop season ("kharif", "rabi", etc.)
        crop: crop name
        geometry: GeoJSON-like dict of farm location (Point/Polygon)
        sowing_date: YYYY-MM-DD string
        duration_days: crop duration (default = 120 days)
    """

    # Get historical window
    window = get_last_year_season_window(sowing_date, duration_days)
    print(f"\n[INFO] Using last year's season window for features:")
    print(window)

    # Fetch features for historical season
    features = fetch_features(geometry, window["historical_sowing"], season, crop)

    print("\n[INFO] Features fetched from GEE:")
    for k, v in features.items():
        print(f"   {k}: {v}")

    encoder = load_encoder()
    scaler = load_scaler()
    model = load_model()

    # Encode categorical vars
    crop_encoded = safe_label_transform(encoder["crop"], crop)
    season_encoded = safe_label_transform(encoder["season"], season)

    # Build raw feature vector in same order as training
    raw_features = np.array([[
        crop_encoded, season_encoded,
        features["ndvi"], features["lst"], features["windspeed"], features["temperature"],
        features["total_rainfall"], features["relative_humidity"], features["rsm"],
        features["N"], features["P"], features["K"]
    ]])

    print("\n[INFO] Raw feature vector before scaling:")
    print(raw_features)

    # Scale numeric features
    final_features = scaler.transform(raw_features)

    print("\n[INFO] Scaled feature vector:")
    print(final_features)

    # Predict yield
    prediction = model.predict(final_features)[0]

    return {
        "predicted_yield": float(prediction),
        "parameters": features,
        "window": window
    }

def fetch_features_only(year: int, season: str, crop: str, geometry: dict, sowing_date: str, duration_days: int = 120):
    """
    Fetch only the features (NDVI, LST, rainfall, RSM, etc.) for a farm location
    using last year's seasonal window, without predicting yield.
    """
    # Get historical season window
    window = get_last_year_season_window(sowing_date, duration_days)
    print(f"\n[INFO] Using last year's season window for features:")
    print(window)

    # Fetch features from GEE for historical season
    features = fetch_features(geometry, window["historical_sowing"], season, crop)

    print("\n[INFO] Features fetched from GEE:")
    for k, v in features.items():
        print(f"   {k}: {v}")

    return {
        "parameters": features,
        "window": window
    }
