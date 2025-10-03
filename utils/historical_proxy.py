# utils/historical_proxy.py
from dateutil.relativedelta import relativedelta
import datetime

def get_last_year_window(sowing_date_str: str, crop: str, get_crop_duration_fn):
    """
    Shift the sowing->harvest window 1 year back.
    """
    sowing_date = datetime.datetime.strptime(sowing_date_str, "%Y-%m-%d")
    sowing_prev = sowing_date - relativedelta(years=1)
    harvest_prev = sowing_prev + datetime.timedelta(days=get_crop_duration_fn(crop))
    return sowing_prev.strftime("%Y-%m-%d"), harvest_prev.strftime("%Y-%m-%d")
