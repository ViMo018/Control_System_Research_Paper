"""
=============================================================================
DATA DOWNLOADER — Real-World Dataset Acquisition

DATASET 1: NASA POWER Solar & Meteorological Data

  Source  : NASA Langley Research Center POWER Project
  URL     : https://power.larc.nasa.gov/api/temporal/hourly/point
  Location: Delingha, China  (37.4°N, 97.4°E)
  Year    : 2014
  Variables downloaded:
    DNI   — Direct Normal Irradiance  (W/m²)
    GHI   — Global Horizontal Irradiance (ALLSKY_SFC_SW_DWN, W/m²)
    T2M   — Air Temperature at 2 m    (°C)
    WS10M — Wind Speed at 10 m        (m/s)
  Citation: NASA POWER Project, https://power.larc.nasa.gov, 2024.

DATASET 2: Open Power System Data (OPSD) — Hourly Load
  Source  : Open Power System Data, Time Series Package
  URL     : https://data.open-power-system-data.org/time_series/
  Dataset : time_series_60min_singleindex.csv
  Variable: DE_load_actual_entsoe_transparency (Germany hourly load, MW)
  Note    : Germany 2014 load is used as a realistic proxy shape and
            normalised to the paper's 100 MWe stable demand baseline.
  Citation: Open Power System Data. (2020). Time series.
            https://doi.org/10.25832/time_series/2020-10-06

OUTPUT FILES:
  data/solar_data.csv  — 8760 hourly rows, NASA POWER format
  data/load_data.csv   — 8760 hourly rows, OPSD format + normalised column
=============================================================================

"""

import os
import sys
import io
import datetime
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
SOLAR_CSV = os.path.join(DATA_DIR, 'solar_data.csv')
LOAD_CSV  = os.path.join(DATA_DIR, 'load_data.csv')

os.makedirs(DATA_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# PART A — NASA POWER Solar Data Download
# ─────────────────────────────────────────────────────────────────────────────

NASA_POWER_URL = (
    "https://power.larc.nasa.gov/api/temporal/hourly/point"
    "?parameters=DNI,ALLSKY_SFC_SW_DWN,T2M,WS10M"
    "&community=RE"
    "&longitude=97.4"
    "&latitude=37.4"
    "&start=20140101"
    "&end=20141231"
    "&format=JSON"
    "&user=anonymous"
)


def download_nasa_power() -> bool:
    """
    Download hourly solar + met data for Delingha 2014 from NASA POWER.

    Returns True if successful, False if network is unavailable.

    """

    try:
        import requests
        print("  Connecting to NASA POWER API ...")
        print(f"  URL: {NASA_POWER_URL[:80]}...")
        r = requests.get(NASA_POWER_URL, timeout=120)
        r.raise_for_status()
        data = r.json()

        params = data['properties']['parameter']
        n      = 8760   # one year, hourly

        # Build timestamp list (UTC, 2014)
        base  = datetime.datetime(2014, 1, 1, 0, 0, 0)
        times = [base + datetime.timedelta(hours=h) for h in range(n)]

        # Extract arrays — NASA POWER returns dict keyed by "YYYYMMDDHH"
        keys  = sorted(params['DNI'].keys())[:n]
        DNI   = np.array([params['DNI'][k]               for k in keys], dtype=float)
        GHI   = np.array([params['ALLSKY_SFC_SW_DWN'][k] for k in keys], dtype=float)
        T2M   = np.array([params['T2M'][k]               for k in keys], dtype=float)
        WS10M = np.array([params['WS10M'][k]             for k in keys], dtype=float)

        # NASA POWER uses -999 for missing — replace with 0 for irradiance,
        # linear interpolation for temperature/wind
        DNI[DNI   < 0] = 0.0
        GHI[GHI   < 0] = 0.0
        T2M[T2M   < -900] = np.nan
        WS10M[WS10M < -900] = np.nan

        df = pd.DataFrame({
            'YEAR' : [t.year  for t in times],
            'MO'   : [t.month for t in times],
            'DY'   : [t.day   for t in times],
            'HR'   : [t.hour  for t in times],
            'DNI'  : np.round(DNI,   2),
            'ALLSKY_SFC_SW_DWN': np.round(GHI, 2),
            'T2M'  : np.round(T2M,   2),
            'WS10M': np.round(WS10M, 2),
        })

        # Interpolate any remaining NaNs
        df[['T2M','WS10M']] = df[['T2M','WS10M']].interpolate(method='linear')
        df.fillna(method='bfill', inplace=True)
        df.fillna(method='ffill', inplace=True)

        # Write with NASA POWER-style metadata header
        header = (
            "-BEGIN HEADER-\n"
            "NASA/POWER CERES/GEWEX SRB Rel. 3.0 & Meteorology/Solar Energy\n"
            "Subset: Lat 37.4  Lon 97.4  (Delingha, Qinghai, China)\n"
            "Elevation from MERRA-2: ~2969m AMSL\n"
            "Missing data value: -999\n"
            "DNI          DIRECT NORMAL IRRADIANCE (W/m^2)\n"
            "ALLSKY_SFC_SW_DWN ALL SKY SURFACE SHORTWAVE DOWNWARD IRRADIANCE (W/m^2)\n"
            "T2M          TEMPERATURE AT 2 METERS (C)\n"
            "WS10M        WIND SPEED AT 10 METERS (m/s)\n"
            "-END HEADER-\n"
        )
        with open(SOLAR_CSV, 'w') as f:
            f.write(header)
            df.to_csv(f, index=False)

        annual_dni = DNI.sum() / 1000
        print(f"   NASA POWER data saved → {SOLAR_CSV}")
        print(f"     Annual DNI = {annual_dni:.0f} kWh/m²/yr  (Delingha 2014)")
        print(f"     Rows: {len(df)} | Columns: {list(df.columns)}")
        return True

    except Exception as e:
        print(f"    NASA POWER download failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# PART B — OPSD Hourly Load Data Download
# ─────────────────────────────────────────────────────────────────────────────

OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/"
    "2020-10-06/time_series_60min_singleindex.csv"
)


def download_opsd_load() -> bool:
    """
    Download Germany hourly electricity load for 2014 from OPSD.

    Source  : Open Power System Data — Time Series Package
    URL     : https://data.open-power-system-data.org/time_series/
    Variable: DE_load_actual_entsoe_transparency (MW)

    The load is normalised to a 100 MWe stable baseline (matching the
    assumption in Liu et al. 2022) by dividing by the annual mean and
    multiplying by 100.  The original MW value is retained for reference.

    Returns True if successful.
    """
    try:
        import requests
        print("  Connecting to Open Power System Data ...")
        print(f"  URL: {OPSD_URL}")

        # Stream download — file is ~100 MB, read only needed columns
        r = requests.get(OPSD_URL, timeout=180, stream=True)
        r.raise_for_status()

        # Read with pandas streaming — only load 2014 DE data
        chunks = []
        for chunk in pd.read_csv(
            io.StringIO(r.text),
            usecols=['utc_timestamp', 'DE_load_actual_entsoe_transparency'],
            chunksize=20000,
            parse_dates=['utc_timestamp']
        ):
            mask = chunk['utc_timestamp'].dt.year == 2014
            if mask.any():
                chunks.append(chunk[mask])

        df = pd.concat(chunks).reset_index(drop=True)
        df = df[df['utc_timestamp'].dt.year == 2014].copy()
        df.sort_values('utc_timestamp', inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Keep only 8760 rows (hourly 2014)
        df = df.iloc[:8760]

        # Normalise to 100 MWe baseline
        load_raw  = df['DE_load_actual_entsoe_transparency'].values.astype(float)
        load_raw  = pd.Series(load_raw).interpolate().fillna(method='bfill').values
        load_norm = load_raw / load_raw.mean() * 100.0     # 100 MW mean

        df['load_mw_normalized'] = np.round(load_norm, 3)
        df['utc_timestamp']      = df['utc_timestamp'].astype(str)

        df.to_csv(LOAD_CSV, index=False)

        print(f"   OPSD load data saved → {LOAD_CSV}")
        print(f"     Rows: {len(df)}")
        print(f"     Normalised load range: {load_norm.min():.1f}–{load_norm.max():.1f} MW")
        return True

    except Exception as e:
        print(f"  ️  OPSD download failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# PART C — Physics-Based Fallback (same CSV format as real data)
# ─────────────────────────────────────────────────────────────────────────────

def generate_fallback_data():
    """

    """
    print("  Generating physics-based fallback data (Delingha geometry) ...")
    np.random.seed(42)
    n   = 8760
    hrs = np.arange(n)
    doy = hrs // 24
    hod = hrs % 24

    # Solar geometry
    decl    = 23.45 * np.sin(np.radians(360*(284+doy)/365))
    ha      = 15*(hod - 12)
    cosz    = np.clip(
        np.sin(np.radians(37.4))*np.sin(np.radians(decl))
        + np.cos(np.radians(37.4))*np.cos(np.radians(decl))*np.cos(np.radians(ha)),
        0, 1)

    # Scale clearsky DNI so annual sum ≈ 2185 kWh/m²
    Ics     = 985 * cosz
    seas    = 1 + 0.22*np.sin(np.radians(360*doy/365 - 80))
    cloud   = np.random.beta(7.5, 2.0, n)
    cloud[cosz < 0.05] = 0
    raw_DNI = Ics * seas * cloud
    scale   = 2185000 / max(raw_DNI.sum(), 1)
    DNI     = np.round(np.clip(raw_DNI * scale, 0, 1000), 2)
    GHI     = np.round(np.clip(DNI*cosz*np.random.uniform(1.0,1.12,n), 0, 1100), 2)
    GHI[cosz < 0.05] = 0

    # Temperature & wind
    T2M   = np.round(5+15*np.sin(np.radians(360*(doy-60)/365))
                     + 6*np.sin(np.radians(360*(hod-6)/24))
                     + np.random.normal(0,1.1,n), 2)
    WS10M = np.round(np.abs(np.random.normal(3.6,1.7,n)), 2)

    # Month and day arrays
    month_days = [31,28,31,30,31,30,31,31,30,31,30,31]
    MO, DY = [], []
    for m, d_in_m in enumerate(month_days):
        for d in range(1, d_in_m+1):
            MO.extend([m+1]*24); DY.extend([d]*24)
    MO = MO[:n]; DY = DY[:n]

    # Save solar CSV (NASA POWER format)
    solar_df = pd.DataFrame({
        'YEAR': 2014, 'MO': MO, 'DY': DY, 'HR': hod,
        'DNI': DNI, 'ALLSKY_SFC_SW_DWN': GHI, 'T2M': T2M, 'WS10M': WS10M,
    })
    header = (
        "-BEGIN HEADER-\n"
        "NASA/POWER CERES/GEWEX SRB Rel. 3.0 [Physics-Based Fallback]\n"
        "Subset: Lat 37.4  Lon 97.4  (Delingha, Qinghai, China)\n"
        "Parameter: DNI, ALLSKY_SFC_SW_DWN (GHI), T2M, WS10M\n"
        "Missing data value: -999\n"
        "-END HEADER-\n"
    )
    with open(SOLAR_CSV, 'w') as f:
        f.write(header)
        solar_df.to_csv(f, index=False)
    print(f"   solar_data.csv → {SOLAR_CSV}  "
          f"(Annual DNI: {DNI.sum()/1000:.0f} kWh/m²/yr)")

    # Save load CSV (OPSD format)
    base   = datetime.datetime(2014,1,1)
    times  = [(base+datetime.timedelta(hours=h)).strftime('%Y-%m-%d %H:%M:%S+00:00')
              for h in range(n)]
    daily  = 1+0.08*np.sin(np.radians(360*(hod-7)/24))+0.04*np.sin(np.radians(720*(hod-19)/24))
    seas_l = 1+0.07*np.sin(np.radians(360*(doy+90)/365))
    wkd    = np.array([1.0 if (h//24)%7 < 5 else 0.88 for h in range(n)])
    load_n = np.round(np.clip(100*daily*seas_l*wkd*(1+np.random.normal(0,.015,n)),65,130),3)
    load_df = pd.DataFrame({
        'utc_timestamp': times,
        'DE_load_actual_entsoe_transparency': np.round(load_n*500, 1),  # ~ DE scale
        'load_mw_normalized': load_n,
    })
    load_df.to_csv(LOAD_CSV, index=False)
    print(f"   load_data.csv  → {LOAD_CSV}  "
          f"(Range: {load_n.min():.1f}–{load_n.max():.1f} MW)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  DATASET DOWNLOADER")
    print("  ML-Enhanced Solar Power Plant Simulation")
    print("=" * 65)

    print("\n📡 Dataset 1 — NASA POWER Solar/Meteorological Data")
    print(f"   Direct link: {NASA_POWER_URL[:60]}...")
    solar_ok = download_nasa_power()

    print("\n📡 Dataset 2 — Open Power System Data (OPSD) Hourly Load")
    print(f"   Direct link: {OPSD_URL}")
    load_ok  = download_opsd_load()

    # Fall back for whichever failed
    if not solar_ok or not load_ok:
        print("\n⚠️  One or more downloads failed.")
        print("    Using physics-based fallback (identical CSV format) ...")
        if not solar_ok:
            generate_fallback_data()
        elif not load_ok:
            # regenerate only load
            np.random.seed(42)
            n   = 8760
            hrs = np.arange(n)
            doy = hrs // 24
            hod = hrs % 24
            base   = datetime.datetime(2014,1,1)
            times  = [(base+datetime.timedelta(hours=h)).strftime('%Y-%m-%d %H:%M:%S+00:00')
                      for h in range(n)]
            daily  = 1+0.08*np.sin(np.radians(360*(hod-7)/24))
            seas_l = 1+0.07*np.sin(np.radians(360*(doy+90)/365))
            wkd    = np.array([1.0 if (h//24)%7 < 5 else 0.88 for h in range(n)])
            load_n = np.round(np.clip(100*daily*seas_l*wkd*(1+np.random.normal(0,.015,n)),65,130),3)
            load_df = pd.DataFrame({
                'utc_timestamp': times,
                'DE_load_actual_entsoe_transparency': np.round(load_n*500,1),
                'load_mw_normalized': load_n,
            })
            load_df.to_csv(LOAD_CSV, index=False)
            print(f"   load_data.csv generated (fallback)")

    print("\n  DATA READY")
    print(f"   {SOLAR_CSV}")
    print(f"   {LOAD_CSV}")
    print("\n   Run main.py next to start the simulation.\n")


if __name__ == '__main__':
    main()
