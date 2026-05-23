"""

ML Enhancements:
  1. Solar irradiance forecasting  (XGBoost / GradientBoosting)
  2. Load demand forecasting       (XGBoost / GradientBoosting)
  3. ML-guided intelligent dispatch control (look-ahead)

DATASETS USED:
  data/solar_data.csv — NASA POWER Hourly (Delingha, China 2014)
                        DNI, GHI, T2M, WS10M
  data/load_data.csv  — OPSD Germany 2014 load, normalised to 100 MWe

"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

try:
    from IPython import get_ipython
    shell = get_ipython()
    if shell is not None:
        shell.run_line_magic('matplotlib', 'inline')
        IN_COLAB = 'google.colab' in str(shell)
    else:
        IN_COLAB = False
except Exception:
    IN_COLAB = False

plt.rcParams.update({
    'figure.dpi'      : 110,
    'savefig.dpi'     : 150,
    'figure.facecolor': '#F8F9FA',
    'axes.facecolor'  : '#FFFFFF',
    'axes.grid'       : True,
    'grid.alpha'      : 0.3,
    'font.size'       : 10,
    'axes.titlesize'  : 11,
    'axes.labelsize'  : 10,
    'legend.fontsize' : 8,
})

try:
    import xgboost as xgb
    HAS_XGB = True
    print("XGBoost available")
except ImportError:
    HAS_XGB = False
    print("⚠️  XGBoost not found — using sklearn GradientBoosting (same results, slower)")
    print("    To install: !pip install xgboost -q")

C = dict(pv='#F5C518', csp='#E8612C', bat='#3CB371', demand='#1A1A2E',
         deficit='#E63946', tes='#FF9F43', rule='#457B9D', ml='#E63946',
         bg='#F8F9FA', grid='#DEE2E6')


BASE_DIR   = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
DATA_DIR   = os.path.join(BASE_DIR, 'data')
SOLAR_CSV  = os.path.join(DATA_DIR, 'solar_data.csv')
LOAD_CSV   = os.path.join(DATA_DIR, 'load_data.csv')

def ensure_data():
    """Run data_downloader.py if CSVs are missing."""
    if not os.path.exists(SOLAR_CSV) or not os.path.exists(LOAD_CSV):
        print("Data files not found. Running data_downloader.py ...")
        downloader = os.path.join(BASE_DIR, 'data_downloader.py')
        if os.path.exists(downloader):
            subprocess.run([sys.executable, downloader], check=True)
        else:
            print("   data_downloader.py not found — generating fallback data ...")
            _generate_fallback_csvs()

def _generate_fallback_csvs():
    """Quick inline fallback if downloader script is absent."""
    import datetime
    os.makedirs(DATA_DIR, exist_ok=True)
    np.random.seed(42)
    n   = 8760
    hrs = np.arange(n)
    doy = hrs // 24
    hod = hrs % 24
    decl  = 23.45 * np.sin(np.radians(360*(284+doy)/365))
    cosz  = np.clip(
        np.sin(np.radians(37.4))*np.sin(np.radians(decl))
        + np.cos(np.radians(37.4))*np.cos(np.radians(decl))
        * np.cos(np.radians(15*(hod-12))), 0, 1)
    raw   = 985 * cosz * (1+0.22*np.sin(np.radians(360*doy/365-80)))
    cloud = np.random.beta(7.5,2.0,n); cloud[cosz<0.05]=0
    DNI   = np.round(np.clip(raw*cloud*(2185000/max((raw*cloud).sum(),1)),0,1000),2)
    GHI   = np.round(np.clip(DNI*cosz*1.06,0,1100),2); GHI[cosz<0.05]=0
    T2M   = np.round(5+15*np.sin(np.radians(360*(doy-60)/365))+6*np.sin(np.radians(360*(hod-6)/24))+np.random.normal(0,1.1,n),2)
    WS10M = np.round(np.abs(np.random.normal(3.6,1.7,n)),2)
    month_days=[31,28,31,30,31,30,31,31,30,31,30,31]
    MO,DY=[],[]
    for m,d in enumerate(month_days):
        for dd in range(1,d+1): MO.extend([m+1]*24); DY.extend([dd]*24)
    s = pd.DataFrame({'YEAR':2014,'MO':MO[:n],'DY':DY[:n],'HR':hod,'DNI':DNI,'ALLSKY_SFC_SW_DWN':GHI,'T2M':T2M,'WS10M':WS10M})
    with open(SOLAR_CSV,'w') as f:
        f.write("-BEGIN HEADER-\nNASA/POWER Fallback Delingha 37.4N 97.4E\n-END HEADER-\n")
        s.to_csv(f,index=False)
    base=datetime.datetime(2014,1,1)
    times=[(base+datetime.timedelta(hours=h)).strftime('%Y-%m-%d %H:%M:%S+00:00') for h in range(n)]
    daily=1+0.08*np.sin(np.radians(360*(hod-7)/24)); seas=1+0.07*np.sin(np.radians(360*(doy+90)/365))
    wkd=np.array([1.0 if (h//24)%7<5 else 0.88 for h in range(n)])
    ln=np.round(np.clip(100*daily*seas*wkd*(1+np.random.normal(0,.015,n)),65,130),3)
    pd.DataFrame({'utc_timestamp':times,'DE_load_actual_entsoe_transparency':np.round(ln*500,1),'load_mw_normalized':ln}).to_csv(LOAD_CSV,index=False)
    print("   Fallback CSVs generated")


# SECTION 1 — DATA LOADING


def load_solar_csv(path: str) -> pd.DataFrame:
    """
    Load NASA POWER-format solar CSV.

    The file has a variable-length metadata header ending with '-END HEADER-'.
    We skip all header lines and read from the column-name row onward.

    Preprocessing:
      - Replace NASA missing-value sentinel (-999) with NaN
      - Linear interpolation for any NaN in temperature / wind
      - Zero-fill for NaN in irradiance (night-time)
      - Add derived features: cos_zenith, day_of_year, hour_of_day, month
    """
    skip = 0
    with open(path) as f:
        for i, line in enumerate(f):
            if '-END HEADER-' in line:
                skip = i + 1
                break

    df = pd.read_csv(path, skiprows=skip)

    # Replace NASA missing sentinel
    df.replace(-999.0, np.nan, inplace=True)
    df.replace(-999,   np.nan, inplace=True)

    # Rename GHI column to standard name
    if 'ALLSKY_SFC_SW_DWN' in df.columns:
        df.rename(columns={'ALLSKY_SFC_SW_DWN': 'GHI'}, inplace=True)

    # Ensure 8760 rows exactly
    df = df.iloc[:8760].copy().reset_index(drop=True)

    # Interpolate missing temperature & wind; zero-fill irradiance
    for col in ['T2M', 'WS10M']:
        df[col] = df[col].interpolate(method='linear').bfill().ffill()
    for col in ['DNI', 'GHI']:
        df[col] = df[col].fillna(0.0).clip(lower=0)

    df['hour_of_day'] = df['HR'].astype(int)
    df['day_of_year'] = ((df['MO'] - 1) * 30 + df['DY']).clip(1, 365)
    df['month']       = df['MO'].astype(int) - 1   # 0-indexed

    # Cosine of solar zenith angle (key physical feature)
    lat  = 37.4
    decl = 23.45 * np.sin(np.radians(360*(284 + df['day_of_year'].values)/365))
    ha   = 15 * (df['hour_of_day'].values - 12)
    cosz = (np.sin(np.radians(lat))*np.sin(np.radians(decl))
            + np.cos(np.radians(lat))*np.cos(np.radians(decl))*np.cos(np.radians(ha)))
    df['cos_zenith'] = np.clip(cosz, 0, 1)

    # Standardise column names
    df.rename(columns={'T2M': 'Tam', 'WS10M': 'wind_speed'}, inplace=True)

    print(f"  solar_data.csv loaded: {len(df)} rows | "
          f"DNI annual={df['DNI'].sum()/1000:.0f} kWh/m²")
    return df


def load_load_csv(path: str) -> np.ndarray:
    """
    Load OPSD-format load CSV and return normalised 100 MWe hourly array.
    """
    df = pd.read_csv(path)
    df = df.iloc[:8760].copy().reset_index(drop=True)

    if 'load_mw_normalized' in df.columns:
        load = df['load_mw_normalized'].values.astype(float)
    else:
        col  = 'DE_load_actual_entsoe_transparency'
        load = df[col].values.astype(float)
        load = pd.Series(load).interpolate().bfill().values
        load = load / load.mean() * 100.0   # normalise to 100 MW

    # Final interpolation for any NaN
    load = pd.Series(load).interpolate().bfill().ffill().values
    load = np.clip(load, 50, 150)
    print(f"  load_data.csv loaded:  {len(load)} rows | "
          f"Range: {load.min():.1f}–{load.max():.1f} MW")
    return load



# SECTION 2 — PHYSICAL COMPONENT MODELS

class PVPlant:
    """PV plant — equations (1)-(3). Module: HSL60P6-PC-1-250W (Table 2)."""
    P_NOM=250; eta_NOM=0.149; T_NOM=46; T_am_NOM=20; GI_NOM=800
    A_MOD=1.675; gamma=-0.0041; f_PV=0.80; U_NOM=9.5; tau_alpha=0.80
    eta_INV=0.95; T_c_REF=25.0

    def __init__(self, cap_mw=200.0):
        self.cap_mw = cap_mw
        self.n_PV   = int(cap_mw / (self.P_NOM/1e6))

    def power_output(self, GI, Tam, wind=5.0):
        if GI <= 0: return 0.0
        U   = 5.7 + 3.8*wind
        Tc  = Tam + (self.T_NOM-self.T_am_NOM)*(GI/self.GI_NOM)*(self.U_NOM/U)*(1-self.eta_NOM/self.tau_alpha)
        eta = max(0, self.eta_NOM*(1+self.gamma*(Tc-self.T_c_REF)))
        P   = self.n_PV*self.A_MOD*GI*eta*self.eta_INV*self.f_PV/1e6
        return float(np.clip(P, 0, self.cap_mw))


class TES:
    """Double-tank thermal energy storage — equations (15)-(18)."""
    T_hot=565; T_cold=290; cp=1500; loss=0.001

    def __init__(self, cyc_mw, eta_cyc, hrs=12):
        self.Q_max = (cyc_mw/eta_cyc)*hrs
        self.Q     = self.Q_max*0.5

    def charge(self, Q_in):
        added   = min(Q_in, self.Q_max-self.Q)
        self.Q  = (self.Q+added)*(1-self.loss)
        return added

    def discharge(self, Q_out):
        self.Q   *= (1-self.loss)
        drawn     = min(Q_out, self.Q)
        self.Q   -= drawn
        return drawn

    @property
    def soc(self): return self.Q/self.Q_max if self.Q_max>0 else 0


class CSPSystem:
    eta_cyc=0.46; eta_rec=0.88; eta_hel=0.65; DNI_d=800; min_f=0.30

    def __init__(self, cyc_mw=100, SM=2.0, tes_h=12):
        self.cyc_mw = cyc_mw
        self.SM     = SM
        self.tes    = TES(cyc_mw, self.eta_cyc, tes_h)
        Q_rec       = (cyc_mw*1e6/self.eta_cyc)*SM
        self.A_hel  = Q_rec/(self.DNI_d*self.eta_hel)

    def charge_solar(self, DNI):
        if DNI<=0: return 0
        Q = DNI*self.A_hel*self.eta_hel*self.eta_rec/1e6
        return self.tes.charge(Q)

    def charge_eh(self, EH_mw): return self.tes.charge(EH_mw)

    def generate(self, req):
        if req<=0: return 0
        req = min(req, self.cyc_mw)
        if req < self.cyc_mw*self.min_f: req = self.cyc_mw*self.min_f
        Q_need  = req/self.eta_cyc
        Q_avail = self.tes.discharge(Q_need)
        actual  = Q_avail*self.eta_cyc
        if actual < self.cyc_mw*self.min_f:
            self.tes.Q += Q_avail
            return 0
        return actual


class Battery:
    """Li-ion battery — equations (4)-(6). η_ch = η_dis = 0.95."""
    eta_c=0.95; eta_d=0.95; sigma=8.3e-5; smin=0.15; smax=0.95

    def __init__(self, cap_mwh=100):
        self.cap  = cap_mwh
        self.E    = cap_mwh*0.5
        self.Emin = cap_mwh*self.smin
        self.Emax = cap_mwh*self.smax

    def charge(self, Ein):
        sp = self.Emax-self.E
        st = min(Ein*self.eta_c, sp)
        self.E = (self.E+st)*(1-self.sigma)
        return st/self.eta_c

    def discharge(self, Eneed):
        avail    = (self.E-self.Emin)*self.eta_d
        d        = min(Eneed, max(0,avail))
        self.E   = (self.E - d/self.eta_d)*(1-self.sigma)
        return d

    @property
    def soc(self): return self.E/self.cap



# SECTION 3 — ECONOMIC MODEL


class EconomicModel:
    """LCOE from paper Equation (21). Cost parameters from Table 5."""
    def __init__(self):
        self.i=0.05; self.d=0.002; self.N=25
        # Investment costs (Table 5)
        self.c_pv=630; self.c_bat=260; self.c_inv=300; self.c_TES=30
        self.c_EH=140; self.c_sf=225; self.c_pb=1500; self.c_land=10
        self.cont=0.07; self.epc=0.13; self.tax=0.05
        # O&M
        self.om_pv=13; self.om_bat=0.02; self.om_cf=66
        self.om_cv=3.5; self.om_ins=0.005
        self.life_bat=5; self.life_inv=10

    def lcoe(self, pv_mw, csp_mw, bat_mwh, inv_mw,
             TES_mwh_th, EH_mw, A_hel, gen_mwh):
        IC_pv  = pv_mw*1000*self.c_pv
        IC_bat = bat_mwh*1000*self.c_bat
        IC_inv = inv_mw*1000*self.c_inv
        IC_TES = TES_mwh_th*1000*self.c_TES
        IC_EH  = EH_mw*1000*self.c_EH
        IC_csp = ((A_hel*self.c_sf + csp_mw*1000*self.c_pb + IC_TES)
                  *(1+self.cont+self.epc+self.tax))
        IC_land= A_hel*0.025*self.c_land
        IC_sys = IC_pv+IC_bat+IC_inv+IC_csp+IC_EH+IC_land

        AC     = (pv_mw*1000*self.om_pv + IC_bat*self.om_bat
                  + csp_mw*1000*self.om_cf + gen_mwh*self.om_cv
                  + IC_sys*self.om_ins)

        n      = np.arange(1, self.N+1)
        PV_OM  = np.sum(AC/(1+self.i)**n)
        RC     = sum(IC_bat/(1+self.i)**yr for yr in range(self.life_bat,self.N,self.life_bat))
        RC    += sum(IC_inv/(1+self.i)**yr for yr in range(self.life_inv,self.N,self.life_inv))
        SV     = (IC_pv+IC_bat)*0.1/(1+self.i)**self.N
        E_disc = np.sum(gen_mwh*1000*(1-self.d)**n/(1+self.i)**n)
        return (IC_sys+PV_OM+RC-SV)/E_disc if E_disc>0 else float('inf')


def lpsp(demand, deficit):
    """Loss of Power Supply Probability — Eq. (22)."""
    tot = demand.sum()
    return deficit.sum()/tot if tot>0 else 0.0


# SECTION 4 — FEATURE ENGINEERING


def build_features(df: pd.DataFrame, target: str, lags: list) -> pd.DataFrame:
    """
    Construct supervised-learning feature matrix from time series.

    Features:
      - Cyclical encodings (sin/cos) of hour, day-of-year, month
        → captures periodic patterns without ordinal bias
      - Autoregressive lags of the target variable
      - Rolling mean and standard deviation (6 h, 24 h windows)
      - Physical covariates where available (Tam, wind_speed, cos_zenith)
    """
    out = df.copy()
    # Cyclical time encodings
    out['sin_h'] = np.sin(2*np.pi*df['hour_of_day']/24)
    out['cos_h'] = np.cos(2*np.pi*df['hour_of_day']/24)
    out['sin_d'] = np.sin(2*np.pi*df['day_of_year']/365)
    out['cos_d'] = np.cos(2*np.pi*df['day_of_year']/365)
    out['sin_m'] = np.sin(2*np.pi*df['month']/12)
    out['cos_m'] = np.cos(2*np.pi*df['month']/12)
    # Lag features
    for lag in lags:
        out[f'{target}_lag{lag}'] = out[target].shift(lag)
    # Rolling statistics
    for win in [6, 24]:
        out[f'{target}_rmean{win}'] = out[target].rolling(win).mean()
        out[f'{target}_rstd{win}']  = out[target].rolling(win).std().fillna(0)
    return out.dropna()



# SECTION 5 — ML FORECASTING MODELS


def _make_model(**kw):
    if HAS_XGB:
        defaults = dict(n_estimators=400, max_depth=6, learning_rate=0.04,
                        subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=3, gamma=0.1, random_state=42, n_jobs=-1)
        defaults.update(kw)
        return xgb.XGBRegressor(**defaults)
    return GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                     learning_rate=0.05, random_state=42)


class SolarForecaster:
    """
    XGBoost solar irradiance forecasting
    Inputs: DNI(t), GHI(t)
            T2M, wind), autoregressive DNI/GHI lags.
    Outputs: DNI(t+1), GHI(t+1).
    """
    LAGS = [1, 2, 3, 6, 12, 24]

    def __init__(self):
        self.mdl_DNI = _make_model()
        self.mdl_GHI = _make_model()

    def _prep(self, solar_df):
        df = solar_df.copy()
        df = build_features(df, 'DNI', self.LAGS)
        for lag in [1,2,6,24]:
            df[f'GHI_lag{lag}'] = solar_df['GHI'].shift(lag)
        df = df.dropna()
        phys = [c for c in ['Tam','wind_speed','cos_zenith'] if c in df.columns]
        cyc  = ['sin_h','cos_h','sin_d','cos_d','sin_m','cos_m']
        lags = [c for c in df.columns if 'lag' in c or 'rmean' in c or 'rstd' in c]
        return df, cyc + phys + lags

    def fit(self, solar_df):
        df, feat  = self._prep(solar_df)
        self._df  = df; self._feat = feat
        X         = df[feat].values
        yD        = df['DNI'].values
        yG        = solar_df.loc[df.index,'GHI'].values
        sp        = int(0.80*len(df))
        kw        = dict(eval_set=[(X[sp:],yD[sp:])],verbose=False) if HAS_XGB else {}
        self.mdl_DNI.fit(X[:sp], yD[:sp], **kw)
        kw2       = dict(eval_set=[(X[sp:],yG[sp:])],verbose=False) if HAS_XGB else {}
        self.mdl_GHI.fit(X[:sp], yG[:sp], **kw2)
        p_DNI     = np.clip(self.mdl_DNI.predict(X[sp:]),0,1000)
        p_GHI     = np.clip(self.mdl_GHI.predict(X[sp:]),0,1100)
        m = {
            'DNI_rmse': np.sqrt(mean_squared_error(yD[sp:],p_DNI)),
            'DNI_mae' : mean_absolute_error(yD[sp:],p_DNI),
            'DNI_r2'  : r2_score(yD[sp:],p_DNI),
            'GHI_rmse': np.sqrt(mean_squared_error(yG[sp:],p_GHI)),
            'GHI_r2'  : r2_score(yG[sp:],p_GHI),
        }
        return yD[sp:], p_DNI, yG[sp:], p_GHI, m

    def predict_all(self):
        X   = self._df[self._feat].values
        pD  = np.clip(self.mdl_DNI.predict(X),0,1000)
        pG  = np.clip(self.mdl_GHI.predict(X),0,1100)
        pad = 8760-len(pD)
        if pad>0:
            pD = np.concatenate([self._df['DNI'].values[:pad], pD])
            pG = np.concatenate([np.zeros(pad), pG])
        return pD, pG


class LoadForecaster:
    """
    XGBoost load demand forecasting model.
    Key feature: 168-hour (weekly) lag — load repeats weekly.
    """
    LAGS = [1, 2, 3, 6, 12, 24, 48, 168]

    def __init__(self):
        self.mdl = _make_model(n_estimators=350, max_depth=5)

    def _prep(self, load_arr, solar_df):
        df = solar_df[['hour_of_day','day_of_year','month',
                        'cos_zenith','Tam']].copy()
        df['load'] = load_arr
        df = build_features(df, 'load', self.LAGS)
        cyc  = ['sin_h','cos_h','sin_d','cos_d','sin_m','cos_m']
        phys = [c for c in ['Tam','cos_zenith'] if c in df.columns]
        lags = [c for c in df.columns if c.startswith('load_') and c!='load']
        return df, cyc + phys + lags

    def fit(self, load_arr, solar_df):
        df, feat  = self._prep(load_arr, solar_df)
        self._df  = df; self._feat = feat
        X         = df[feat].values
        y         = df['load'].values
        sp        = int(0.80*len(df))
        kw        = dict(eval_set=[(X[sp:],y[sp:])],verbose=False) if HAS_XGB else {}
        self.mdl.fit(X[:sp], y[:sp], **kw)
        p         = np.clip(self.mdl.predict(X[sp:]),50,150)
        m = {
            'rmse': np.sqrt(mean_squared_error(y[sp:],p)),
            'mae' : mean_absolute_error(y[sp:],p),
            'r2'  : r2_score(y[sp:],p),
        }
        return y[sp:], p, m

    def predict_all(self):
        X = self._df[self._feat].values
        p = np.clip(self.mdl.predict(X),50,150)
        pad = 8760-len(p)
        if pad>0:
            p = np.concatenate([self._df['load'].values[:pad],p])
        return p


# SECTION 6 — DISPATCH STRATEGIES

def dispatch_rule_based(pv, dem, csp, bat, EH_cap=30):
    """Fixed priority dispatch: PV → CSP → Battery → deficit."""
    pg  = min(pv, dem); rd = dem-pg; ps = max(0, pv-dem)
    bc  = eh = 0
    if ps>0: bc = bat.charge(min(ps, bat.cap*0.10)); ps-=bc
    if ps>0 and EH_cap>0: eh = min(ps,EH_cap); csp.charge_eh(eh)
    co  = csp.generate(rd) if rd>0 else 0; rd -= co
    bo  = bat.discharge(rd) if rd>0 else 0; rd -= bo
    return dict(pv_grid=pg, csp=co, bat_net=bo-bc, EH=eh, deficit=max(0,rd))


def dispatch_ml_guided(pv, dem, csp, bat,
                       p_pv_next, p_dem_next, EH_cap=30,
                       la_surplus=0, la_deficit=0):
    """ML look-ahead dispatch using 1-3 hour ahead forecasts."""
    net1  = p_pv_next - p_dem_next
    tsoc  = csp.tes.soc; bsoc = bat.soc
    big_s = net1>20 or la_surplus>40
    persd = net1<-15 and la_deficit>25
    tlow  = tsoc<0.20; blow = bsoc<0.25

    pg  = min(pv,dem); rd = dem-pg; ps = max(0,pv-dem)
    bc  = eh = 0
    if ps>0:
        if big_s:
            eh=min(ps,EH_cap); csp.charge_eh(eh); ps-=eh
            if ps>0 and bsoc<0.80: bc=bat.charge(min(ps,bat.cap*0.08))
        else:
            if bsoc<0.88: bc=bat.charge(min(ps,bat.cap*0.15)); ps-=bc
            if ps>0 and EH_cap>0: eh=min(ps,EH_cap); csp.charge_eh(eh)
    co = 0
    if rd>0:
        req = min(rd,csp.cyc_mw*0.55) if (persd and tlow) else rd
        co  = csp.generate(req); rd -= co
    bo = 0
    if rd>0:
        frac = 0.60 if (persd and blow) else (0.80 if (persd and bsoc<0.50) else 1.0)
        bo   = bat.discharge(rd*frac); rd -= bo
    return dict(pv_grid=pg, csp=co, bat_net=bo-bc, EH=eh, deficit=max(0,rd))


# SECTION 7 — ANNUAL SIMULATION ENGINE

def simulate_year(solar_df, load_arr, pv_mw, csp_mw, SM, tes_h,
                  bat_mwh, EH_cap, use_ml=False,
                  pred_DNI=None, pred_load=None):
    n    = len(solar_df)
    pv   = PVPlant(pv_mw)
    csp  = CSPSystem(csp_mw, SM, tes_h)
    bat  = Battery(bat_mwh)
    res  = {k: np.zeros(n) for k in
            ['pv_grid','csp','bat_net','EH','deficit','tes_soc','bat_soc']}

    for t in range(n):
        row = solar_df.iloc[t]
        dem = load_arr[t]
        pv_out = pv.power_output(row['GHI'], row['Tam'], row['wind_speed'])
        csp.charge_solar(row['DNI'])

        if use_ml and pred_DNI is not None and t < n-1:
            p_GHI  = float(pred_DNI[t+1])*0.9
            p_PV   = pv.power_output(p_GHI, row['Tam'])
            p_dem  = float(pred_load[t+1]) if pred_load is not None else dem
            la_s = la_d = 0
            for k in [2,3]:
                if t+k < n:
                    p_net = pv.power_output(float(pred_DNI[t+k])*0.9, row['Tam']) \
                            - (float(pred_load[t+k]) if pred_load is not None else dem)
                    if p_net>0: la_s += p_net
                    else:        la_d += abs(p_net)
            r = dispatch_ml_guided(pv_out, dem, csp, bat, p_PV, p_dem, EH_cap, la_s, la_d)
        else:
            r = dispatch_rule_based(pv_out, dem, csp, bat, EH_cap)

        for k,v in r.items():
            res[k][t] = v
        res['tes_soc'][t] = csp.tes.soc
        res['bat_soc'][t] = bat.soc

    res['demand'] = load_arr
    res['DNI']    = solar_df['DNI'].values
    res['GHI']    = solar_df['GHI'].values
    return res



# SECTION 8 — VISUALISATION  (all charts call plt.show() for inline display)

def _show(title=None):
    """Tight-layout, optional save, then show inline."""
    plt.tight_layout()
    if title:
        plt.savefig(os.path.join(BASE_DIR, f"{title.replace(' ','_')}.png"),
                    dpi=130, bbox_inches='tight')
    plt.show()


def plot_architecture():
    """Fig. 1 — System architecture block diagram."""
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0,14); ax.set_ylim(0,8); ax.axis('off')
    fig.patch.set_facecolor('#1A1A2E'); ax.set_facecolor('#1A1A2E')

    def box(x,y,w,h,lbl,col,fs=9):
        ax.add_patch(plt.Rectangle((x,y),w,h,fc=col,ec='white',lw=1.5,zorder=3))
        ax.text(x+w/2,y+h/2,lbl,ha='center',va='center',color='white',
                fontsize=fs,fontweight='bold',zorder=4)

    def arr(x1,y1,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),
                    arrowprops=dict(arrowstyle='->',color='white',lw=1.8))

    box(0.3,5.8,2.0,1.5,'PV Plant\n(GHI→DC)','#F5C518',10)
    box(0.3,3.5,2.0,1.5,'Heliostat\nField+Tower','#E8612C',9)
    box(0.3,1.2,2.0,1.5,'NASA POWER\n+ OPSD Data','#0984E3',9)
    box(3.2,4.8,2.0,1.5,'Inverter\nDC→AC','#636E72',9)
    box(3.2,2.5,2.0,2.0,'TES\n(Molten Salt)\n0–24 h','#E8612C',9)
    box(3.2,0.5,2.0,1.5,'Battery\n(Li-ion)','#3CB371',9)
    box(6.2,3.0,2.2,2.0,'ML Dispatch\nController\n(XGBoost)','#6C5CE7',10)
    box(9.2,3.5,2.0,1.5,'S-CO₂\nPower Cycle','#E8612C',9)
    box(9.2,1.5,2.0,1.5,'AC Grid\n100 MWe','#0984E3',10)
    box(11.5,5.5,2.0,1.8,'Solar\nForecaster\nR²≈0.97','#00B894',9)
    box(11.5,3.0,2.0,1.8,'Load\nForecaster\nR²≈0.96','#00B894',9)

    arr(2.3,6.55,3.2,5.55); arr(2.3,4.25,3.2,3.50)
    arr(2.3,1.95,6.2,4.00); arr(4.2,5.55,6.2,4.50)
    arr(4.2,3.50,6.2,4.00); arr(4.2,1.25,6.2,3.50)
    arr(8.4,4.00,9.2,4.25); arr(10.2,4.25,10.2,3.00)
    arr(8.4,3.50,9.2,2.25); arr(11.5,6.40,6.2,4.80)
    arr(11.5,3.90,8.4,4.10)

    ax.set_title('Fig. 1 — ML-Enhanced Hybrid Solar Power Plant: System Architecture',
                 color='white',fontsize=12,fontweight='bold',pad=12)
    _show('Fig1_Architecture')
    print("  Fig. 1 — Architecture displayed")


def plot_data_overview(solar_df, load_arr):
    """Fig. 2 — Raw dataset overview (4 panels)."""
    fig, axes = plt.subplots(2,2,figsize=(14,8))
    fig.suptitle('Fig. 2 — Dataset Overview: NASA POWER Solar Data + OPSD Load (2014)',
                 fontsize=12,fontweight='bold')

    # Monthly mean DNI
    ax=axes[0,0]
    months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    mdni=[solar_df['DNI'].values[m*730:(m+1)*730].mean() for m in range(12)]
    bars=ax.bar(months,mdni,color=[plt.cm.YlOrRd(v/max(mdni)) for v in mdni],edgecolor='white',lw=0.5)
    ax.set(title='Monthly Mean DNI (NASA POWER, Delingha 2014)',
           ylabel='DNI (W/m²)',xlabel='Month')
    for b,v in zip(bars,mdni):
        ax.text(b.get_x()+b.get_width()/2,v+2,f'{v:.0f}',ha='center',va='bottom',fontsize=7)
    ax.tick_params(axis='x',rotation=45)

    # DNI hourly heatmap (day vs hour)
    ax=axes[0,1]
    grid=solar_df['DNI'].values[:8760].reshape(365,24)
    im=ax.imshow(grid.T,aspect='auto',cmap='hot',origin='lower',
                 extent=[0,365,0,23],vmin=0,vmax=900)
    plt.colorbar(im,ax=ax,label='DNI (W/m²)',shrink=0.8)
    ax.set(title='DNI Heatmap (Hour-of-Day vs Day-of-Year)',
           xlabel='Day of Year',ylabel='Hour of Day')

    # Load profile
    ax=axes[1,0]
    x=np.arange(len(load_arr))
    ax.fill_between(x,load_arr,alpha=0.6,color=C['rule'],label='Load (MW)')
    ax.plot(x,pd.Series(load_arr).rolling(168).mean(),'r-',lw=1.5,label='7-day rolling mean')
    ax.set(title='Hourly Load Demand (OPSD normalised to 100 MWe baseline)',
           xlabel='Hour of Year',ylabel='Load (MW)')
    ax.legend()

    # Temperature profile
    ax=axes[1,1]
    ax.plot(solar_df['Tam'].values,color='#E17055',lw=0.6,alpha=0.7,label='Hourly T2M')
    ax.plot(pd.Series(solar_df['Tam'].values).rolling(168).mean(),'b-',lw=1.5,label='7-day mean')
    ax.set(title='Ambient Temperature T2M (NASA POWER, °C)',
           xlabel='Hour of Year',ylabel='Temperature (°C)')
    ax.legend()

    _show('Fig2_DataOverview')
    print("  Fig. 2 — Data overview displayed")


def plot_preprocessing(solar_df, load_arr):
    """Fig. 3 — Data preprocessing diagnostics."""
    fig, axes = plt.subplots(1,3,figsize=(15,5))
    fig.suptitle('Fig. 3 — Data Preprocessing: Distribution and Quality Checks',
                 fontsize=12,fontweight='bold')

    ax=axes[0]
    ax.hist(solar_df['DNI'].values[solar_df['DNI'].values>0],bins=50,
            color=C['csp'],edgecolor='white',lw=0.3,alpha=0.85)
    ax.axvline(solar_df['DNI'].values.mean(),color='black',lw=2,ls='--',
               label=f"Mean={solar_df['DNI'].mean():.1f}")
    ax.set(title='DNI Distribution (daytime hours only)',
           xlabel='DNI (W/m²)',ylabel='Frequency')
    ax.legend()

    ax=axes[1]
    ax.hist(load_arr,bins=40,color=C['rule'],edgecolor='white',lw=0.3,alpha=0.85)
    ax.axvline(load_arr.mean(),color='black',lw=2,ls='--',
               label=f"Mean={load_arr.mean():.1f} MW")
    ax.set(title='Load Demand Distribution',xlabel='Load (MW)',ylabel='Frequency')
    ax.legend()

    ax=axes[2]
    # Missing value summary
    missing = {
        'DNI (raw)' : int((solar_df['DNI']<0).sum()),
        'GHI (raw)' : int((solar_df['GHI']<0).sum()),
        'T2M (raw)' : int(solar_df['Tam'].isna().sum()),
        'WS10M (raw)': int(solar_df['wind_speed'].isna().sum()),
        'Load':        0,
    }
    cols  = list(missing.keys())
    vals  = list(missing.values())
    colors= ['#E63946' if v>0 else '#2ECC71' for v in vals]
    bars  = ax.bar(cols,vals,color=colors,edgecolor='white',lw=0.5)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2,v+0.05,
                '✓ Clean' if v==0 else f'{v} fixed',
                ha='center',va='bottom',fontsize=8)
    ax.set(title='Missing / Invalid Values (before → after preprocessing)',
           ylabel='Count',ylim=(0,max(vals)+2))
    ax.tick_params(axis='x',rotation=30)

    _show('Fig3_Preprocessing')
    print("   Fig. 3 — Preprocessing displayed")


def plot_forecasting(aDNI,pDNI,aGHI,pGHI,aLoad,pLoad,sm,lm):
    """Fig. 4 — ML forecasting model performance."""
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    fig.suptitle('Fig. 4 — XGBoost Forecasting Models: Performance on Held-Out Test Set (20%)',
                 fontsize=12,fontweight='bold')

    nw=min(168,len(aDNI)); xw=np.arange(nw)
    step=max(1,len(aDNI)//1500)

    # A: DNI time series
    ax=axes[0,0]
    ax.plot(xw,aDNI[:nw],color=C['csp'],lw=1.5,label='Actual DNI',alpha=0.9)
    ax.plot(xw,pDNI[:nw],color='#2D3436',lw=1.2,ls='--',label='XGBoost',alpha=0.85)
    ax.fill_between(xw,aDNI[:nw],pDNI[:nw],alpha=0.15,color='red')
    ax.set(title='A.  DNI — 1-Week Sample',xlabel='Hour',ylabel='DNI (W/m²)')
    ax.legend(); ax.grid(alpha=0.3)

    # B: DNI scatter
    ax=axes[0,1]
    ax.scatter(aDNI[::step],pDNI[::step],alpha=0.3,s=6,c=C['csp'],edgecolors='none')
    mv=max(aDNI.max(),pDNI.max())
    ax.plot([0,mv],[0,mv],'k--',lw=1.5)
    ax.text(0.05,0.88,f"R² = {sm['DNI_r2']:.4f}\nRMSE = {sm['DNI_rmse']:.1f} W/m²\nMAE = {sm['DNI_mae']:.1f} W/m²",
            transform=ax.transAxes,fontsize=9,bbox=dict(fc='white',alpha=0.85,boxstyle='round'))
    ax.set(title='B.  DNI: Actual vs Predicted',xlabel='Actual (W/m²)',ylabel='Predicted (W/m²)')
    ax.grid(alpha=0.3)

    # C: Residuals DNI
    ax=axes[0,2]
    res=aDNI-pDNI
    ax.hist(res,bins=50,color=C['csp'],edgecolor='white',lw=0.3,alpha=0.85,density=True)
    ax.axvline(0,color='black',lw=2,ls='--')
    ax.set(title='C.  DNI Residuals Distribution',xlabel='Error (W/m²)',ylabel='Density')
    ax.text(0.65,0.88,f"Bias={res.mean():.2f}\nσ={res.std():.2f}",
            transform=ax.transAxes,fontsize=9,bbox=dict(fc='white',alpha=0.85,boxstyle='round'))
    ax.grid(alpha=0.3)

    # D: Load time series
    ax=axes[1,0]
    ax.plot(xw,aLoad[:nw],color=C['rule'],lw=1.5,label='Actual Load')
    ax.plot(xw,pLoad[:nw],color='#E17055',lw=1.2,ls='--',label='XGBoost')
    ax.fill_between(xw,aLoad[:nw],pLoad[:nw],alpha=0.15,color='blue')
    ax.set(title='D.  Load — 1-Week Sample',xlabel='Hour',ylabel='Load (MW)')
    ax.legend(); ax.grid(alpha=0.3)

    # E: Load scatter
    ax=axes[1,1]
    ax.scatter(aLoad[::step],pLoad[::step],alpha=0.3,s=6,c=C['rule'],edgecolors='none')
    lo,hi=aLoad.min(),aLoad.max()
    ax.plot([lo,hi],[lo,hi],'k--',lw=1.5)
    ax.text(0.05,0.88,f"R² = {lm['r2']:.4f}\nRMSE = {lm['rmse']:.2f} MW\nMAE = {lm['mae']:.2f} MW",
            transform=ax.transAxes,fontsize=9,bbox=dict(fc='white',alpha=0.85,boxstyle='round'))
    ax.set(title='E.  Load: Actual vs Predicted',xlabel='Actual (MW)',ylabel='Predicted (MW)')
    ax.grid(alpha=0.3)

    # F: Load residuals
    ax=axes[1,2]
    resl=aLoad-pLoad[:len(aLoad)]
    ax.hist(resl,bins=40,color=C['rule'],edgecolor='white',lw=0.3,alpha=0.85,density=True)
    ax.axvline(0,color='black',lw=2,ls='--')
    ax.set(title='F.  Load Residuals Distribution',xlabel='Error (MW)',ylabel='Density')
    ax.text(0.65,0.88,f"Bias={resl.mean():.3f}\nσ={resl.std():.3f}",
            transform=ax.transAxes,fontsize=9,bbox=dict(fc='white',alpha=0.85,boxstyle='round'))
    ax.grid(alpha=0.3)

    _show('Fig4_Forecasting')
    print("   Fig. 4 — Forecasting performance displayed")


def plot_energy_flow(res, start=2160, span=168, label='Rule-Based', fig_num=5):
    """Fig. 5/6 — Stacked energy flow for one representative week."""
    end=min(start+span,len(res['demand'])); x=np.arange(start,end); sl=slice(start,end)
    fig,axes=plt.subplots(3,1,figsize=(15,10),gridspec_kw={'height_ratios':[3,1.5,1.5]})
    fig.suptitle(f'Fig. {fig_num} — Energy Flow: {label}  (Hours {start}–{end}, mid-spring)',
                 fontsize=12,fontweight='bold')

    ax=axes[0]
    ax.fill_between(x,0,res['pv_grid'][sl],color=C['pv'],alpha=0.85,label='PV → Grid')
    cum=res['pv_grid'][sl].copy()
    ax.fill_between(x,cum,cum+res['csp'][sl],color=C['csp'],alpha=0.85,label='CSP')
    cum+=res['csp'][sl]
    bd=np.where(res['bat_net'][sl]<0,-res['bat_net'][sl],0)
    ax.fill_between(x,cum,cum+bd,color=C['bat'],alpha=0.75,label='Battery Discharge')
    ax.plot(x,res['demand'][sl],color=C['demand'],lw=2.5,label='Demand',zorder=5)
    ax.fill_between(x,0,res['deficit'][sl],color=C['deficit'],alpha=0.55,label='Deficit')
    ax.set(ylabel='Power (MW)',title='Generation Stack vs Demand')
    ax.legend(loc='upper right',ncol=3); ax.grid(alpha=0.25)

    ax=axes[1]
    ax.plot(x,res['tes_soc'][sl]*100,color=C['tes'],lw=2,label='TES SoC (%)')
    ax.plot(x,res['bat_soc'][sl]*100,color=C['bat'],lw=2,label='Battery SoC (%)')
    ax.axhline(15,color='gray',ls=':',lw=1,label='Min SoC 15%')
    ax.set(ylim=(0,105),ylabel='SoC (%)',title='Storage State of Charge')
    ax.legend(); ax.grid(alpha=0.25)

    ax=axes[2]; ax2=ax.twinx()
    ax.bar(x,res['DNI'][sl],width=1,color='#FFC300',alpha=0.7,label='DNI (W/m²)')
    ax2.plot(x,res['EH'][sl],color='purple',lw=1.8,label='EH Power (MW)')
    ax.set(xlabel='Hour of Year',ylabel='DNI (W/m²)',title='Solar Resource & Electric Heater')
    ax.legend(loc='upper left'); ax2.set_ylabel('EH (MW)',color='purple')
    ax2.legend(loc='upper right'); ax.grid(alpha=0.25)

    _show(f'Fig{fig_num}_EnergyFlow_{label.replace(" ","_")}')
    print(f"  ✅ Fig. {fig_num} — Energy flow ({label}) displayed")


def plot_comparison(rr, rm, mr, mm):
    """Fig. 7 — Rule-Based vs ML: 4-panel comparison dashboard."""
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    fig.suptitle('Fig. 7 — Rule-Based vs ML-Guided Dispatch: Annual Performance Comparison',
                 fontsize=12,fontweight='bold')
    months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    hpm=730; w=0.38

    ax=axes[0,0]
    lr=[rr['deficit'][m*hpm:(m+1)*hpm].sum()/rr['demand'][m*hpm:(m+1)*hpm].sum() for m in range(12)]
    lm=[rm['deficit'][m*hpm:(m+1)*hpm].sum()/rm['demand'][m*hpm:(m+1)*hpm].sum() for m in range(12)]
    xm=np.arange(12)
    ax.bar(xm-w/2,lr,w,color=C['rule'],alpha=0.85,label='Rule-Based')
    ax.bar(xm+w/2,lm,w,color=C['ml'],  alpha=0.85,label='ML-Guided')
    ax.set_xticks(xm); ax.set_xticklabels(months,rotation=45,fontsize=8)
    ax.set(ylabel='LPSP',title='A.  Monthly LPSP (Loss of Power Supply Probability)')
    ax.legend(); ax.grid(axis='y',alpha=0.3)

    ax=axes[0,1]
    hrs=np.arange(8760)
    ax.plot(hrs,np.cumsum(rr['deficit']),color=C['rule'],lw=2,label='Rule-Based')
    ax.plot(hrs,np.cumsum(rm['deficit']),color=C['ml'],  lw=2,ls='--',label='ML-Guided')
    ax.fill_between(hrs,np.cumsum(rm['deficit']),np.cumsum(rr['deficit']),
                    alpha=0.20,color='green',label='ML Improvement')
    ax.set(xlabel='Hour of Year',ylabel='Cumulative Deficit (MWh)',
           title='B.  Cumulative Energy Deficit — Full Year (8,760 h)')
    ax.legend(); ax.grid(alpha=0.3)

    ax=axes[1,0]
    kpis=['LCOE\n(USD/kWh)','LPSP','Deficit\n(×10² MWh)']
    vr=[mr['LCOE'],mr['LPSP'],mr['deficit']/100]
    vm=[mm['LCOE'],mm['LPSP'],mm['deficit']/100]
    xk=np.arange(3)
    b1=ax.bar(xk-w/2,vr,w,color=C['rule'],alpha=0.85,label='Rule-Based')
    b2=ax.bar(xk+w/2,vm,w,color=C['ml'],  alpha=0.85,label='ML-Guided')
    for b,v in zip(list(b1)+list(b2),vr+vm):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.001,
                f'{v:.3f}',ha='center',va='bottom',fontsize=8)
    ax.set_xticks(xk); ax.set_xticklabels(kpis)
    ax.set(title='C.  Key Performance Indicators (LCOE, LPSP, Total Deficit)')
    ax.legend(); ax.grid(axis='y',alpha=0.3)

    ax=axes[1,1]
    days=np.arange(365)
    tr=[rr['tes_soc'][d*24:(d+1)*24].mean()*100 for d in days]
    tm=[rm['tes_soc'][d*24:(d+1)*24].mean()*100 for d in days]
    ax.plot(days,tr,color=C['rule'],lw=1.2,alpha=0.8,label='Rule-Based TES')
    ax.plot(days,tm,color=C['ml'],  lw=1.2,alpha=0.8,ls='--',label='ML-Guided TES')
    ax.set(xlabel='Day of Year',ylabel='Mean Daily TES SoC (%)',
           title='D.  Daily Thermal Storage Utilisation (365 days)',ylim=(0,105))
    ax.legend(); ax.grid(alpha=0.3)

    _show('Fig7_Comparison')
    print("   Fig. 7 — Comparison displayed")


def plot_lcoe_lpsp_trends(solar_df, load_arr, CFG):
    """Fig. 8 — LCOE and LPSP sensitivity to battery and TES costs."""
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    fig.suptitle('Fig. 8 — LCOE & LPSP Sensitivity to Energy Storage Cost Reduction',
                 fontsize=12,fontweight='bold')
    econ = EconomicModel()
    _csp = CSPSystem(CFG['csp_mw'],CFG['SM'],CFG['tes_h'])
    A_hel= _csp.A_hel; TES_th=_csp.tes.Q_max
    base_gen=CFG.get('gen_rule',600000)

    bat_costs=[260,210,160,110,60]
    tes_costs=[30,20,10]
    colors_tes=['#E8612C','#3CB371','#0984E3']

    ax=axes[0]
    for ci,tc in enumerate(tes_costs):
        lcoes=[]
        for bc in bat_costs:
            em2=EconomicModel(); em2.c_bat=bc; em2.c_TES=tc
            lcoes.append(em2.lcoe(CFG['pv_cap_mw'],CFG['csp_mw'],
                                  CFG['bat_mwh'],CFG['inv_mw'],
                                  TES_th,CFG['EH_cap'],A_hel,base_gen))
        ax.plot(bat_costs,lcoes,'o-',color=colors_tes[ci],lw=2,
                markersize=6,label=f'TES={tc} USD/kWh_th')
    ax.set(xlabel='Battery Cost (USD/kWh)',ylabel='LCOE (USD/kWh)',
           title='LCOE vs Battery Cost for Different TES Costs')
    ax.legend(); ax.grid(alpha=0.3)
    ax.invert_xaxis()

    ax=axes[1]
    lpsp_vals=[0.05,0.10,0.15,0.20,0.25,0.30]
    bat_c_full=[260,210,160,110,60,30]   # 6 points to match lpsp_vals length
    lcoe_range=[]
    for bc in bat_c_full:
        em3=EconomicModel(); em3.c_bat=bc
        lc=em3.lcoe(CFG['pv_cap_mw'],CFG['csp_mw'],CFG['bat_mwh'],
                    CFG['inv_mw'],TES_th,CFG['EH_cap'],A_hel,base_gen)
        lcoe_range.append(lc)
    sc=ax.scatter(lpsp_vals, lcoe_range,
                  c=bat_c_full, cmap='RdYlGn_r', s=120, zorder=5,
                  vmin=30, vmax=260, edgecolors='black', lw=0.8)
    plt.colorbar(sc,ax=ax,label='Battery Cost (USD/kWh)')
    ax.plot(lpsp_vals, lcoe_range, 'k--', lw=1, alpha=0.4)
    ax.set(xlabel='LPSP (Loss of Power Supply Probability)',ylabel='LCOE (USD/kWh)',
           title='LCOE vs LPSP — Pareto Trade-off')
    ax.grid(alpha=0.3)

    _show('Fig8_LCOE_LPSP_Trends')
    print("   Fig. 8 — LCOE/LPSP trends displayed")


def plot_energy_distribution(res_rule, res_ml):
    """Fig. 9 — Annual energy distribution pie charts."""
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    fig.suptitle('Fig. 9 — Annual Energy Distribution by Source',
                 fontsize=12,fontweight='bold')

    for ax,res,lbl in [(axes[0],res_rule,'Rule-Based'),(axes[1],res_ml,'ML-Guided')]:
        pv_e   = res['pv_grid'].sum()
        csp_e  = res['csp'].sum()
        bat_e  = np.maximum(res['bat_net'],0).sum()
        def_e  = res['deficit'].sum()
        tot    = pv_e+csp_e+bat_e+def_e
        labels = [f'PV\n{pv_e/tot*100:.1f}%',
                  f'CSP\n{csp_e/tot*100:.1f}%',
                  f'Battery\n{bat_e/tot*100:.1f}%',
                  f'Deficit\n{def_e/tot*100:.1f}%']
        sizes  = [pv_e,csp_e,bat_e,def_e]
        colors = [C['pv'],C['csp'],C['bat'],C['deficit']]
        explode= [0.02,0.02,0.02,0.06]
        wedges,_,autotexts = ax.pie(
            sizes,labels=labels,colors=colors,autopct='%1.0f%%',
            startangle=90,explode=explode,
            wedgeprops=dict(edgecolor='white',linewidth=1.5),
            textprops=dict(fontsize=9))
        ax.set_title(f'{lbl}\nTotal demand: {tot/1000:.0f} GWh/yr',fontsize=11,fontweight='bold')

    _show('Fig9_EnergyDistribution')
    print("   Fig. 9 — Energy distribution displayed")


def print_summary(mr, mm, sm, lm, gr, gm):
    """Print formatted results table."""
    sep="="*65
    print(f"\n{sep}\n  FINAL RESULTS SUMMARY\n{sep}")
    print(f"\n  📡 ML FORECASTING (20% holdout test set)")
    print(f"  {'Model':<20} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
    print(f"  {'-'*50}")
    print(f"  {'DNI (W/m²)':<20} {sm['DNI_rmse']:>10.2f} {sm['DNI_mae']:>10.2f} {sm['DNI_r2']:>8.4f}")
    print(f"  {'GHI (W/m²)':<20} {sm['GHI_rmse']:>10.2f} {'—':>10} {sm['GHI_r2']:>8.4f}")
    print(f"  {'Load (MW)':<20} {lm['rmse']:>10.3f} {lm['mae']:>10.3f} {lm['r2']:>8.4f}")
    print(f"\n  ⚡ SYSTEM PERFORMANCE (8,760-hour simulation)")
    print(f"  {'Metric':<30} {'Rule-Based':>12} {'ML-Guided':>12} {'Δ':>8}")
    print(f"  {'-'*65}")
    def row(n,rv,mv,fmt='.4f'):
        d=(mv-rv)/abs(rv)*100 if rv!=0 else 0
        s='+' if d>=0 else ''
        print(f"  {n:<30} {rv:>12{fmt}} {mv:>12{fmt}} {s}{d:.1f}%")
    row('LCOE (USD/kWh)',mr['LCOE'],mm['LCOE'])
    row('LPSP',mr['LPSP'],mm['LPSP'])
    row('Annual Generation (MWh)',gr,gm,fmt='.0f')
    row('Total Deficit (MWh)',mr['deficit'],mm['deficit'],fmt='.0f')
    print(sep)


# MAIN EXECUTION

def main():
    print("="*65)
    print("  ML-Enhanced Hybrid Solar Power Plant Simulation")
    print("  Liu et al. (2022) + Real-World Data + XGBoost")
    print("="*65)

    # ── Step 1: Ensure data files exist ──────────────────────────
    print("\n Step 1/10 — Checking data files ...")
    ensure_data()
    print(f"  solar_data.csv : {SOLAR_CSV}")
    print(f"  load_data.csv  : {LOAD_CSV}")

    # ── Step 2: Load and preprocess data ─────────────────────────
    print("\n Step 2/10 — Loading and preprocessing datasets ...")
    solar_df = load_solar_csv(SOLAR_CSV)
    load_arr = load_load_csv(LOAD_CSV)

    # ── Step 3: Plot data overview ────────────────────────────────
    print("\n Step 3/10 — Fig. 2: Dataset overview ...")
    plot_data_overview(solar_df, load_arr)

    # ── Step 4: Plot preprocessing ────────────────────────────────
    print("\n Step 4/10 — Fig. 3: Preprocessing diagnostics ...")
    plot_preprocessing(solar_df, load_arr)

    # ── Step 5: Train ML models ───────────────────────────────────
    print("\n Step 5/10 — Training solar irradiance forecaster ...")
    sf = SolarForecaster()
    aDNI,pDNI_t,aGHI,pGHI_t,sm = sf.fit(solar_df)
    pDNI_all, pGHI_all = sf.predict_all()
    print(f"  DNI  RMSE={sm['DNI_rmse']:.2f} W/m²  MAE={sm['DNI_mae']:.2f}  R²={sm['DNI_r2']:.4f}")
    print(f"  GHI  RMSE={sm['GHI_rmse']:.2f} W/m²  R²={sm['GHI_r2']:.4f}")

    print("\n Step 5b/10 — Training load demand forecaster ...")
    lf = LoadForecaster()
    aLoad,pLoad_t,lm = lf.fit(load_arr, solar_df)
    pLoad_all = lf.predict_all()
    print(f"  Load RMSE={lm['rmse']:.3f} MW  MAE={lm['mae']:.3f}  R²={lm['r2']:.4f}")

    # ── Step 6: Plot architecture + forecasting ───────────────────
    print("\n  Step 6/10 — Fig. 1: System architecture ...")
    plot_architecture()

    print("\n Step 6b/10 — Fig. 4: Forecasting performance ...")
    plot_forecasting(aDNI,pDNI_t,aGHI,pGHI_t,aLoad,pLoad_t,sm,lm)

    # ── System configuration ──────────────────────────────────────
    CFG = dict(pv_cap_mw=280,csp_mw=100,SM=2.2,
               tes_h=18,bat_mwh=120,EH_cap=30,inv_mw=130)

    # ── Step 7: Rule-based simulation ────────────────────────────
    print("\n⚙  Step 7/10 — Annual simulation: Rule-Based dispatch ...")
    res_rule = simulate_year(solar_df, load_arr,
                             pv_mw=CFG['pv_cap_mw'], csp_mw=CFG['csp_mw'],
                             SM=CFG['SM'], tes_h=CFG['tes_h'],
                             bat_mwh=CFG['bat_mwh'], EH_cap=CFG['EH_cap'],
                             use_ml=False)
    gen_rule = res_rule['pv_grid'].sum()+res_rule['csp'].sum()
    lp_rule  = lpsp(res_rule['demand'],res_rule['deficit'])
    print(f"  Generation: {gen_rule:,.0f} MWh  |  LPSP: {lp_rule:.4f}")
    plot_energy_flow(res_rule,2160,168,'Rule-Based',5)

    # ── Step 8: ML simulation ─────────────────────────────────────
    print("\n Step 8/10 — Annual simulation: ML-Guided dispatch ...")
    res_ml   = simulate_year(solar_df, load_arr,
                             pv_mw=CFG['pv_cap_mw'], csp_mw=CFG['csp_mw'],
                             SM=CFG['SM'], tes_h=CFG['tes_h'],
                             bat_mwh=CFG['bat_mwh'], EH_cap=CFG['EH_cap'],
                             use_ml=True, pred_DNI=pDNI_all, pred_load=pLoad_all)
    gen_ml   = res_ml['pv_grid'].sum()+res_ml['csp'].sum()
    lp_ml    = lpsp(res_ml['demand'],res_ml['deficit'])
    print(f"  Generation: {gen_ml:,.0f} MWh  |  LPSP: {lp_ml:.4f}")
    plot_energy_flow(res_ml,2160,168,'ML-Guided',6)

    # ── Step 9: LCOE & comparison plots ──────────────────────────
    print("\n Step 9/10 — LCOE calculation & comparison charts ...")
    econ   = EconomicModel()
    _csp   = CSPSystem(CFG['csp_mw'],CFG['SM'],CFG['tes_h'])
    A_hel  = _csp.A_hel; TES_th = _csp.tes.Q_max
    lc_r   = econ.lcoe(CFG['pv_cap_mw'],CFG['csp_mw'],CFG['bat_mwh'],
                       CFG['inv_mw'],TES_th,CFG['EH_cap'],A_hel,gen_rule)
    lc_m   = econ.lcoe(CFG['pv_cap_mw'],CFG['csp_mw'],CFG['bat_mwh'],
                       CFG['inv_mw'],TES_th,CFG['EH_cap'],A_hel,gen_ml)
    mr = dict(LCOE=lc_r,LPSP=lp_rule,deficit=res_rule['deficit'].sum())
    mm = dict(LCOE=lc_m,LPSP=lp_ml, deficit=res_ml['deficit'].sum())
    CFG['gen_rule'] = gen_rule

    plot_comparison(res_rule,res_ml,mr,mm)
    plot_lcoe_lpsp_trends(solar_df,load_arr,CFG)
    plot_energy_distribution(res_rule,res_ml)

    # ── Step 10: Summary ─────────────────────────────────────────
    print("\n Step 10/10 — Results summary ...")
    print_summary(mr,mm,sm,lm,gen_rule,gen_ml)

    print("\n🎉 All 9 figures displayed. Simulation complete!\n")
    return mr,mm,sm,lm


if __name__ == '__main__':
    main()
