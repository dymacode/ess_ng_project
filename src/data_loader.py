
from __future__ import annotations
import pandas as pd, numpy as np
from pathlib import Path

def _find_time_col(df):
    cand = [c for c in df.columns if 'time' in c.lower() or 'date' in c.lower()]
    return cand[0] if cand else df.columns[0]

def _find_demand_col(df):
    names = ['demand_mw','demand','load_mw','load','power_demand','mw']
    for n in names:
        for c in df.columns:
            if c.lower() == n:
                return c
    nums = df.select_dtypes(include=['number']).columns.tolist()
    return nums[-1] if nums else df.columns[-1]

def _read_time_value(path: Path, value_names=('irradiance','ghi','value')):
    df = pd.read_csv(path)
    tcol = _find_time_col(df)
    vcol = None
    for name in value_names:
        for c in df.columns:
            if c.lower() == name:
                vcol = c; break
        if vcol is not None: break
    if vcol is None:
        nums = df.select_dtypes(include=['number']).columns.tolist()
        vcol = nums[-1] if nums else df.columns[-1]
    ts = pd.to_datetime(df[tcol], errors='coerce', utc=True).dt.tz_convert(None)
    val = pd.to_numeric(df[vcol], errors='coerce')
    return pd.DataFrame({'timestamp': ts, 'value': val}).dropna()

def load_and_build_profiles(data_dir: Path, pv_capacity_mw=120.0, wind_capacity_mw=80.0, pv_eff=0.85,
                            start=None, end=None):
    dem_path = data_dir / "NG_2023_hourly_merged_filled.csv"
    if not dem_path.exists():
        raise FileNotFoundError("Missing NG_2023_hourly_merged_filled.csv")
    ddf_raw = pd.read_csv(dem_path)
    tcol = _find_time_col(ddf_raw)
    dcol = _find_demand_col(ddf_raw)
    ddf = pd.DataFrame({
        'timestamp': pd.to_datetime(ddf_raw[tcol], errors='coerce', utc=True).dt.tz_convert(None),
        'demand_mw': pd.to_numeric(ddf_raw[dcol], errors='coerce')
    }).dropna()

    irr_path = data_dir / "ninja_weather_NG_irradiance_pop_wtd_2023.csv"
    irr = _read_time_value(irr_path, ('irradiance','ghi','value')) if irr_path.exists() else None
    if irr is not None: irr = irr.rename(columns={'value':'irradiance'})

    wnd_path = data_dir / "ninja_weather_NG_wind_speed_pop_wtd_2023.csv"
    wnd = _read_time_value(wnd_path, ('wind_speed','windspeed','value')) if wnd_path.exists() else None
    if wnd is not None: wnd = wnd.rename(columns={'value':'wind_speed'})

    df = ddf.sort_values('timestamp')
    if irr is not None: df = pd.merge_asof(df, irr.sort_values('timestamp'), on='timestamp')
    if wnd is not None: df = pd.merge_asof(df, wnd.sort_values('timestamp'), on='timestamp')
    df = df.set_index('timestamp').resample('1h').mean().interpolate().reset_index()

    if 'irradiance' in df.columns:
        df['pv_mw'] = (df['irradiance'].clip(lower=0)/1000.0).clip(upper=1.2)*pv_capacity_mw*pv_eff
    else:
        df['pv_mw'] = 0.0
    if 'wind_speed' in df.columns:
        v = df['wind_speed'].fillna(0.0).to_numpy()
        v_ci,v_r,v_co = 3.0, 12.0, 25.0
        cf = np.where(v<v_ci,0.0, np.where(v<v_r, ((v-v_ci)/(v_r-v_ci))**3, np.where(v<=v_co,1.0,0.0)))
        df['wind_mw'] = cf*wind_capacity_mw
    else:
        df['wind_mw'] = 0.0
    df['res_mw'] = df['pv_mw'] + df['wind_mw']

    if start: df = df[df['timestamp']>=pd.to_datetime(start)]
    if end:   df = df[df['timestamp']<=pd.to_datetime(end)]
    df['demand_mw'] = np.maximum(pd.to_numeric(df['demand_mw'], errors='coerce').ffill(), 10.0)

    return df.reset_index(drop=True)
