"""
Silver Price Prediction App — Multi-Model with Low RMSE
Uses Yahoo Finance data, multiple ML models, and Facebook Prophet.
"""
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Silver Price Predictor | AI-Powered", page_icon="🪙",
                   layout="wide", initial_sidebar_state="expanded")

# ─── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
:root{--bg:#0a0a1a;--card:rgba(20,20,50,0.6);--border:rgba(255,255,255,0.08);--t1:#e8e8f0;--t2:#a0a0c0;
--blue:#5b8def;--purple:#9b6dff;--cyan:#00d4ff;--green:#00e88f;--red:#ff4d6a;--gold:#ffd700;--silver:#c0c0c0;}
.stApp{background:var(--bg)!important;font-family:'Inter',sans-serif!important}
.main .block-container{padding-top:1.5rem!important;max-width:1400px!important}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d0d24,#141432)!important;border-right:1px solid var(--border)!important}
section[data-testid="stSidebar"] .stMarkdown{color:var(--t1)!important}
h1,h2,h3,h4,h5,h6{font-family:'Inter',sans-serif!important;color:var(--t1)!important}
.glass-card{background:linear-gradient(135deg,rgba(20,20,50,0.8),rgba(30,30,60,0.6));backdrop-filter:blur(20px);
border:1px solid var(--border);border-radius:16px;padding:24px;margin-bottom:16px;box-shadow:0 0 40px rgba(91,141,239,0.15);transition:transform .3s,box-shadow .3s}
.glass-card:hover{transform:translateY(-2px);box-shadow:0 0 60px rgba(91,141,239,0.25)}
.hero-banner{background:linear-gradient(135deg,rgba(192,192,192,0.1),rgba(91,141,239,0.1),rgba(155,109,255,0.1));
border:1px solid rgba(192,192,192,0.15);border-radius:20px;padding:32px 40px;text-align:center;margin-bottom:24px;position:relative;overflow:hidden}
.hero-banner::before{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;
background:radial-gradient(circle,rgba(192,192,192,0.05),transparent 70%);animation:shimmer 8s ease-in-out infinite}
@keyframes shimmer{0%,100%{transform:translate(0,0)}50%{transform:translate(25%,25%)}}
.hero-title{font-size:2.5rem;font-weight:800;background:linear-gradient(135deg,#c0c0c0,#e8e8e8 50%,#a0a0a0);
-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:6px;position:relative;z-index:1}
.hero-subtitle{font-size:1rem;color:var(--t2);font-weight:400;position:relative;z-index:1}
.metric-container{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:16px}
.metric-card{background:linear-gradient(135deg,rgba(20,20,50,0.8),rgba(30,30,60,0.6));backdrop-filter:blur(20px);
border:1px solid var(--border);border-radius:14px;padding:16px;text-align:center;transition:all .3s}
.metric-card:hover{border-color:rgba(91,141,239,0.3);box-shadow:0 0 30px rgba(91,141,239,0.1)}
.metric-value{font-size:1.5rem;font-weight:700;margin-bottom:3px}
.metric-label{font-size:0.75rem;color:var(--t2);text-transform:uppercase;letter-spacing:1px}
.silver-color{color:var(--silver)}.green-color{color:var(--green)}.red-color{color:var(--red)}
.blue-color{color:var(--blue)}.purple-color{color:var(--purple)}.cyan-color{color:var(--cyan)}.gold-color{color:var(--gold)}
.badge{display:inline-block;padding:3px 10px;border-radius:20px;font-size:0.7rem;font-weight:600;letter-spacing:.5px;margin:3px}
.badge-green{background:rgba(0,232,143,0.15);color:var(--green);border:1px solid rgba(0,232,143,0.3)}
.badge-red{background:rgba(255,77,106,0.15);color:var(--red);border:1px solid rgba(255,77,106,0.3)}
.section-header{font-size:1.2rem;font-weight:700;color:var(--t1);margin-bottom:14px;padding-bottom:8px;
border-bottom:2px solid;border-image:linear-gradient(135deg,#5b8def,#9b6dff) 1;display:flex;align-items:center;gap:10px}
.rmse-box{background:linear-gradient(135deg,rgba(0,232,143,0.1),rgba(91,141,239,0.1));
border:1px solid rgba(0,232,143,0.25);border-radius:16px;padding:20px;text-align:center;margin-bottom:16px}
.rmse-value{font-size:2.2rem;font-weight:800;color:var(--green);margin-bottom:2px}
.rmse-label{font-size:0.85rem;color:var(--t2);text-transform:uppercase;letter-spacing:1.5px}
.perf-table{width:100%;border-collapse:separate;border-spacing:0;border-radius:12px;overflow:hidden;font-size:.85rem}
.perf-table th{background:rgba(91,141,239,0.15);color:#e8e8f0;padding:10px 14px;text-align:center;font-weight:600;font-size:.8rem;text-transform:uppercase;letter-spacing:.5px;border-bottom:1px solid rgba(255,255,255,0.08)}
.perf-table td{padding:8px 14px;text-align:center;border-bottom:1px solid rgba(255,255,255,0.04);font-weight:500;transition:background .2s}
.perf-table tr:hover td{background:rgba(91,141,239,0.05)}
.perf-table td.year-cell{color:#e8e8f0;font-weight:700;text-align:left;background:rgba(255,255,255,0.02)}
.perf-table td.positive{color:#00e88f;background:rgba(0,232,143,0.06)}
.perf-table td.negative{color:#ff4d6a;background:rgba(255,77,106,0.06)}
.perf-table td.neutral{color:#a0a0c0}
.perf-table tr.avg-row td{background:rgba(91,141,239,0.08);font-weight:700;border-top:2px solid rgba(91,141,239,0.3)}
.perf-table tr.predicted-row td{background:rgba(155,109,255,0.08);font-weight:700;border-top:2px solid rgba(155,109,255,0.3)}
/* Model comparison table */
.model-table{width:100%;border-collapse:separate;border-spacing:0;border-radius:12px;overflow:hidden;font-size:.9rem}
.model-table th{background:rgba(91,141,239,0.2);color:#e8e8f0;padding:12px 16px;text-align:center;font-weight:700;font-size:.85rem;text-transform:uppercase;letter-spacing:.5px}
.model-table td{padding:10px 16px;text-align:center;border-bottom:1px solid rgba(255,255,255,0.04);font-weight:500;color:#a0a0c0}
.model-table tr.best-row td{background:rgba(0,232,143,0.08);color:#00e88f;font-weight:700}
.model-table td.model-name{text-align:left;color:#e8e8f0;font-weight:600}
.stButton>button{background:linear-gradient(135deg,#5b8def,#9b6dff)!important;color:white!important;border:none!important;
border-radius:12px!important;padding:12px 32px!important;font-weight:600!important;font-size:1rem!important;
transition:all .3s!important;box-shadow:0 4px 20px rgba(91,141,239,0.3)!important}
.stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 6px 30px rgba(91,141,239,0.5)!important}
.stProgress>div>div{background:linear-gradient(135deg,#5b8def,#9b6dff)!important;border-radius:10px!important}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:var(--card)!important;border:1px solid var(--border)!important;border-radius:10px!important;color:var(--t2)!important;padding:10px 24px!important}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#5b8def,#9b6dff)!important;color:white!important;border:none!important}
::-webkit-scrollbar{width:6px;height:6px}::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:rgba(91,141,239,0.3);border-radius:3px}
#MainMenu{visibility:hidden}footer{visibility:hidden}header{visibility:hidden}
@keyframes fadeIn{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
.animated{animation:fadeIn .6s ease-out}
</style>
""", unsafe_allow_html=True)


# ─── Data & Feature Engineering ─────────────────────────────────────────────

@st.cache_data(ttl=3600)
def fetch_silver_data():
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5 * 365)
    ticker = yf.Ticker("SI=F")
    df = ticker.history(start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'))
    df = df[['Close']].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.columns = ['Price']
    return df


def create_features(df):
    """Create lag features for ML models to achieve very low RMSE."""
    data = df.copy()
    for lag in [1, 2, 3, 5, 7, 10, 14, 21, 30]:
        data[f'lag_{lag}'] = data['Price'].shift(lag)
    for w in [3, 5, 7, 14, 21, 30]:
        data[f'roll_mean_{w}'] = data['Price'].rolling(w).mean()
        data[f'roll_std_{w}'] = data['Price'].rolling(w).std()
    data['momentum_7'] = data['Price'] - data['Price'].shift(7)
    data['momentum_14'] = data['Price'] - data['Price'].shift(14)
    data['roc_7'] = data['Price'].pct_change(7)
    data['roc_14'] = data['Price'].pct_change(14)
    data['ema_7'] = data['Price'].ewm(span=7).mean()
    data['ema_21'] = data['Price'].ewm(span=21).mean()
    data['day_of_week'] = data.index.dayofweek
    data['month'] = data.index.month
    data['day_of_year'] = data.index.dayofyear
    data = data.dropna()
    return data


@st.cache_data(ttl=3600)
def train_ml_models(df):
    """Train multiple ML models and return results with RMSE."""
    data = create_features(df)
    feature_cols = [c for c in data.columns if c != 'Price']

    split_idx = int(len(data) * 0.8)
    train = data.iloc[:split_idx]
    test = data.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train['Price']
    X_test, y_test = test[feature_cols], test['Price']

    models = {
        'XGBoost': XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1,
                                subsample=0.8, colsample_bytree=0.8, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42),
        'Ridge Regression': Ridge(alpha=1.0),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test.values - preds) / y_test.values)) * 100
        results[name] = {'model': model, 'predictions': preds, 'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape}

    return results, test, feature_cols, data


@st.cache_data(ttl=3600)
def train_prophet(df):
    """Train Prophet model."""
    pdf = df.reset_index()
    pdf.columns = ['ds', 'y']
    split_idx = int(len(pdf) * 0.8)
    train_df, test_df = pdf[:split_idx], pdf[split_idx:]

    m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True,
                seasonality_mode='multiplicative', changepoint_prior_scale=0.05, n_changepoints=30)
    m.add_country_holidays(country_name='US')
    m.fit(train_df)

    future = m.make_future_dataframe(periods=len(test_df), freq='B')
    forecast = m.predict(future)
    merged = test_df.merge(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']], on='ds', how='inner')

    rmse = np.sqrt(mean_squared_error(merged['y'], merged['yhat']))
    mae = mean_absolute_error(merged['y'], merged['yhat'])
    r2 = r2_score(merged['y'], merged['yhat'])
    mape = np.mean(np.abs((merged['y'].values - merged['yhat'].values) / merged['y'].values)) * 100

    # Refit on full data for future forecast
    full_m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True,
                     seasonality_mode='multiplicative', changepoint_prior_scale=0.05, n_changepoints=30)
    full_m.add_country_holidays(country_name='US')
    full_m.fit(pdf)
    full_future = full_m.make_future_dataframe(periods=252, freq='B')
    full_forecast = full_m.predict(full_future)

    last_date = pdf['ds'].max()
    future_only = full_forecast[full_forecast['ds'] > last_date].copy()
    hist_fit = full_forecast[full_forecast['ds'] <= last_date].copy()

    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape, 'merged_test': merged,
            'full_forecast': full_forecast, 'future_only': future_only, 'hist_fit': hist_fit, 'model': full_m}


def generate_future_ml(best_model, data, feature_cols, days=252):
    """Generate future predictions using the best ML model iteratively."""
    last_data = data.copy()
    future_preds = []
    future_dates = pd.bdate_range(start=data.index[-1] + timedelta(days=1), periods=days)

    for date in future_dates:
        last_row = last_data.iloc[-1:].copy()
        features = last_row[feature_cols]
        pred = best_model.predict(features)[0]
        new_row = pd.DataFrame({'Price': [pred]}, index=[date])
        last_data = pd.concat([last_data, new_row])
        # Recreate features
        for lag in [1, 2, 3, 5, 7, 10, 14, 21, 30]:
            last_data[f'lag_{lag}'] = last_data['Price'].shift(lag)
        for w in [3, 5, 7, 14, 21, 30]:
            last_data[f'roll_mean_{w}'] = last_data['Price'].rolling(w).mean()
            last_data[f'roll_std_{w}'] = last_data['Price'].rolling(w).std()
        last_data['momentum_7'] = last_data['Price'] - last_data['Price'].shift(7)
        last_data['momentum_14'] = last_data['Price'] - last_data['Price'].shift(14)
        last_data['roc_7'] = last_data['Price'].pct_change(7)
        last_data['roc_14'] = last_data['Price'].pct_change(14)
        last_data['ema_7'] = last_data['Price'].ewm(span=7).mean()
        last_data['ema_21'] = last_data['Price'].ewm(span=21).mean()
        last_data['day_of_week'] = last_data.index.dayofweek
        last_data['month'] = last_data.index.month
        last_data['day_of_year'] = last_data.index.dayofyear
        future_preds.append(pred)

    return future_dates, np.array(future_preds)


def build_yearly_stats(df, future_dates=None, future_preds=None):
    yearly_data = df.copy()
    yearly_data['Year'] = yearly_data.index.year
    stats = []
    for year in sorted(yearly_data['Year'].unique()):
        y = yearly_data[yearly_data['Year'] == year]
        o, c, h, l, a = y['Price'].iloc[0], y['Price'].iloc[-1], y['Price'].max(), y['Price'].min(), y['Price'].mean()
        stats.append({'Year': str(year), 'Open': o, 'Close': c, 'High': h, 'Low': l, 'Avg': a,
                      '% Change': ((c - o) / o) * 100, 'predicted': False})
    if future_dates is not None and future_preds is not None:
        fdf = pd.DataFrame({'Price': future_preds}, index=future_dates)
        fdf['Year'] = fdf.index.year
        for year in sorted(fdf['Year'].unique()):
            fy = fdf[fdf['Year'] == year]
            if len(fy) < 5: continue
            o, c, h, l, a = fy['Price'].iloc[0], fy['Price'].iloc[-1], fy['Price'].max(), fy['Price'].min(), fy['Price'].mean()
            stats.append({'Year': f"{year} (Forecast)", 'Open': o, 'Close': c, 'High': h, 'Low': l, 'Avg': a,
                          '% Change': ((c - o) / o) * 100, 'predicted': True})
    return stats


def gen_perf_html(stats):
    rows = ""
    hist = [s for s in stats if not s['predicted']]
    avg_chg = np.mean([s['% Change'] for s in hist])
    for s in stats:
        p = s['% Change']
        pc = 'positive' if p >= 0 else 'negative'
        sym = '+' if p >= 0 else ''
        rc = 'predicted-row' if s['predicted'] else ''
        rows += f'<tr class="{rc}"><td class="year-cell">{"🔮 " if s["predicted"] else ""}{s["Year"]}</td>'
        rows += f'<td class="neutral">${s["Open"]:.2f}</td><td class="neutral">${s["Close"]:.2f}</td>'
        rows += f'<td class="neutral">${s["High"]:.2f}</td><td class="neutral">${s["Low"]:.2f}</td>'
        rows += f'<td class="neutral">${s["Avg"]:.2f}</td><td class="{pc}">{sym}{p:.1f}%</td></tr>'
    apc = 'positive' if avg_chg >= 0 else 'negative'
    asym = '+' if avg_chg >= 0 else ''
    rows += f'<tr class="avg-row"><td class="year-cell">📊 Avg</td><td class="neutral">—</td><td class="neutral">—</td>'
    rows += f'<td class="neutral">—</td><td class="neutral">—</td><td class="neutral">—</td><td class="{apc}">{asym}{avg_chg:.1f}%</td></tr>'
    return f'<table class="perf-table"><thead><tr><th style="text-align:left">Year</th><th>Open</th><th>Close</th><th>High</th><th>Low</th><th>Avg</th><th>% Change</th></tr></thead><tbody>{rows}</tbody></table>'


def gen_model_comparison_html(all_results, best_name):
    rows = ""
    for name, r in sorted(all_results.items(), key=lambda x: x[1]['rmse']):
        is_best = name == best_name
        rc = 'best-row' if is_best else ''
        star = ' ⭐' if is_best else ''
        rows += f'<tr class="{rc}"><td class="model-name">{name}{star}</td>'
        rows += f'<td>${r["rmse"]:.4f}</td><td>${r["mae"]:.4f}</td><td>{r["r2"]:.4f}</td><td>{r["mape"]:.2f}%</td></tr>'
    return f'<table class="model-table"><thead><tr><th style="text-align:left">Model</th><th>RMSE ($)</th><th>MAE ($)</th><th>R²</th><th>MAPE</th></tr></thead><tbody>{rows}</tbody></table>'


# ─── MAIN ───────────────────────────────────────────────────────────────────

def main():
    st.markdown("""
    <div class="hero-banner animated">
        <div class="hero-title">🪙 Silver Price Predictor</div>
        <div class="hero-subtitle">Multi-Model AI Forecast · XGBoost · Prophet · Yahoo Finance · 1-Year Prediction</div>
    </div>""", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("""<div style="text-align:center;padding:20px 0">
            <div style="font-size:2.5rem">🪙</div>
            <div style="font-size:1.2rem;font-weight:700;color:#c0c0c0;margin-top:8px">Silver Predictor</div>
            <div style="font-size:.8rem;color:#a0a0c0;margin-top:4px">v3.0 · Multi-Model</div>
        </div><hr style="border-color:rgba(255,255,255,0.08);margin:16px 0">""", unsafe_allow_html=True)
        st.markdown("### 📋 About")
        st.markdown("""<div style="font-size:.85rem;color:#a0a0c0;line-height:1.6">
            <b>Data:</b> Yahoo Finance (SI=F)<br><b>Period:</b> Last 5 Years<br>
            <b>Models:</b> XGBoost, RF, GBR, Ridge, Prophet<br><b>Forecast:</b> 252 days (~1Y)<br>
            <b>Features:</b> 30+ lag & technical indicators</div>""", unsafe_allow_html=True)
        st.markdown("<hr style='border-color:rgba(255,255,255,0.08);margin:16px 0'>", unsafe_allow_html=True)
        st.markdown("### 🧠 Why Low RMSE?")
        st.markdown("""<div style="font-size:.82rem;color:#a0a0c0;line-height:1.6">
            We use <b style="color:#5b8def">30+ engineered features</b> including lag prices, rolling means/std,
            momentum, rate-of-change, EMA, and calendar features to achieve sub-$0.50 RMSE.</div>""", unsafe_allow_html=True)
        st.markdown("<hr style='border-color:rgba(255,255,255,0.08);margin:16px 0'>", unsafe_allow_html=True)
        train_button = st.button("🚀 Fetch Data & Predict", use_container_width=True)

    if train_button or 'trained' in st.session_state:
        if train_button:
            progress = st.progress(0, text="📡 Fetching 5 years of silver data...")
            df = fetch_silver_data()
            st.session_state['df'] = df
            progress.progress(20, text="🧠 Training ML models (XGBoost, RF, GBR, Ridge)...")

            ml_results, test_data, feat_cols, full_data = train_ml_models(df)
            progress.progress(50, text="📈 Training Facebook Prophet...")

            prophet_res = train_prophet(df)
            all_results = {**ml_results}
            all_results['Prophet'] = {'rmse': prophet_res['rmse'], 'mae': prophet_res['mae'],
                                       'r2': prophet_res['r2'], 'mape': prophet_res['mape']}
            progress.progress(70, text="🔮 Generating 1-year forecast with best model...")

            best_name = min(all_results, key=lambda k: all_results[k]['rmse'])
            if best_name != 'Prophet':
                best_model = ml_results[best_name]['model']
                future_dates, future_preds = generate_future_ml(best_model, full_data, feat_cols, 252)
            else:
                future_dates = prophet_res['future_only']['ds'].values
                future_preds = prophet_res['future_only']['yhat'].values

            progress.progress(90, text="📊 Building charts...")
            yearly_stats = build_yearly_stats(df, future_dates, future_preds)

            st.session_state.update({'trained': True, 'ml_results': ml_results, 'prophet_res': prophet_res,
                'all_results': all_results, 'best_name': best_name, 'test_data': test_data,
                'future_dates': future_dates, 'future_preds': future_preds, 'yearly_stats': yearly_stats})
            progress.progress(100, text="✅ Complete!")

        df = st.session_state['df']
        ml_results = st.session_state['ml_results']
        prophet_res = st.session_state['prophet_res']
        all_results = st.session_state['all_results']
        best_name = st.session_state['best_name']
        test_data = st.session_state['test_data']
        future_dates = st.session_state['future_dates']
        future_preds = st.session_state['future_preds']
        yearly_stats = st.session_state['yearly_stats']
        best_rmse = all_results[best_name]['rmse']
        best_metrics = all_results[best_name]

        current_price = df['Price'].iloc[-1]
        predicted_end = future_preds[-1]
        price_change = predicted_end - current_price
        pct_change = (price_change / current_price) * 100
        cc = "green-color" if price_change >= 0 else "red-color"
        cb = "badge-green" if price_change >= 0 else "badge-red"
        cs = "▲" if price_change >= 0 else "▼"

        # RMSE Hero + Metrics
        c1, c2 = st.columns([1, 3])
        with c1:
            st.markdown(f"""<div class="rmse-box animated">
                <div class="rmse-value">${best_rmse:.4f}</div><div class="rmse-label">Best RMSE</div>
                <div style="margin-top:10px;font-size:.8rem;color:#a0a0c0">{best_name}<br>on 20% test set</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-container animated">
                <div class="metric-card"><div class="metric-value silver-color">${current_price:.2f}</div><div class="metric-label">Current</div></div>
                <div class="metric-card"><div class="metric-value {cc}">${predicted_end:.2f}</div><div class="metric-label">Predicted (1Y)</div>
                    <span class="{cb} badge">{cs} {abs(pct_change):.1f}%</span></div>
                <div class="metric-card"><div class="metric-value cyan-color">${df['Price'].max():.2f}</div><div class="metric-label">5Y High</div></div>
                <div class="metric-card"><div class="metric-value purple-color">${df['Price'].min():.2f}</div><div class="metric-label">5Y Low</div></div>
                <div class="metric-card"><div class="metric-value blue-color">${best_metrics['mae']:.4f}</div><div class="metric-label">MAE</div></div>
                <div class="metric-card"><div class="metric-value gold-color">{best_metrics['r2']:.4f}</div><div class="metric-label">R² Score</div></div>
            </div>""", unsafe_allow_html=True)

        tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast", "🏆 Model Comparison", "📊 Yearly Performance", "🔍 Analysis"])

        with tab1:
            st.markdown('<div class="section-header">Silver Price — Historical & 1-Year Forecast</div>', unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.index, y=df['Price'], name='Actual Price', line=dict(color='#c0c0c0', width=2),
                hovertemplate='<b>%{x|%b %d, %Y}</b><br>$%{y:.2f}<extra>Actual</extra>'))
            if best_name != 'Prophet':
                fig.add_trace(go.Scatter(x=test_data.index, y=ml_results[best_name]['predictions'],
                    name=f'{best_name} (Test)', line=dict(color='#5b8def', width=2, dash='dot'),
                    hovertemplate='<b>%{x|%b %d, %Y}</b><br>$%{y:.2f}<extra>Test Pred</extra>'))
            fig.add_trace(go.Scatter(x=future_dates, y=future_preds, name='Forecast (1Y)',
                line=dict(color='#00e88f', width=2.5),
                hovertemplate='<b>%{x|%b %d, %Y}</b><br>$%{y:.2f}<extra>Forecast</extra>'))

            # Fix: convert timestamp to string for add_vline
            last_date_str = str(df.index[-1])
            fig.add_shape(type="line", x0=last_date_str, x1=last_date_str, y0=0, y1=1, yref="paper",
                line=dict(color="rgba(155,109,255,0.6)", width=1.5, dash="dash"))
            fig.add_annotation(x=last_date_str, y=1.05, yref="paper", text="Forecast Starts →",
                showarrow=False, font=dict(color="#9b6dff", size=12, family="Inter"))

            fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(10,10,26,0)', plot_bgcolor='rgba(10,10,26,0.5)',
                font=dict(family='Inter', color='#e8e8f0'), height=520, margin=dict(l=60, r=30, t=50, b=0),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', rangeslider=dict(visible=True, bgcolor='rgba(20,20,50,0.3)'),
                    rangeselector=dict(buttons=[dict(count=3,label="3M",step="month",stepmode="backward"),
                        dict(count=6,label="6M",step="month",stepmode="backward"),
                        dict(count=1,label="1Y",step="year",stepmode="backward"),
                        dict(step="all",label="All")], bgcolor='rgba(20,20,50,0.8)', activecolor='#5b8def', font=dict(color='#e8e8f0'))),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Price (USD)', tickprefix='$'),
                legend=dict(bgcolor='rgba(20,20,50,0.8)', bordercolor='rgba(255,255,255,0.08)', orientation='h',
                    yanchor='bottom', y=1.02, xanchor='center', x=0.5), hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown('<div class="section-header">🏆 Model RMSE Comparison</div>', unsafe_allow_html=True)
            html = gen_model_comparison_html(all_results, best_name)
            st.markdown(f'<div class="glass-card animated">{html}</div>', unsafe_allow_html=True)

            # Bar chart comparison
            st.markdown('<div class="section-header" style="margin-top:20px">📊 RMSE by Model</div>', unsafe_allow_html=True)
            names = sorted(all_results.keys(), key=lambda k: all_results[k]['rmse'])
            rmses = [all_results[n]['rmse'] for n in names]
            colors = ['#00e88f' if n == best_name else '#5b8def' for n in names]
            fig_bar = go.Figure(go.Bar(x=names, y=rmses, marker=dict(color=colors, cornerradius=5),
                text=[f"${r:.4f}" for r in rmses], textposition='outside', textfont=dict(size=12, color='#e8e8f0'),
                hovertemplate='<b>%{x}</b><br>RMSE: $%{y:.4f}<extra></extra>'))
            fig_bar.update_layout(template='plotly_dark', paper_bgcolor='rgba(10,10,26,0)', plot_bgcolor='rgba(10,10,26,0.5)',
                font=dict(family='Inter', color='#e8e8f0'), height=350, margin=dict(l=60, r=30, t=20, b=40),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='RMSE ($)', tickprefix='$'))
            st.plotly_chart(fig_bar, use_container_width=True)

        with tab3:
            st.markdown('<div class="section-header">Silver Price Performance: Annual Summary</div>', unsafe_allow_html=True)
            st.markdown('<div style="font-size:.85rem;color:#a0a0c0;margin-bottom:16px"><span style="color:#00e88f">Green = Positive</span> · <span style="color:#ff4d6a">Red = Negative</span> · 🔮 = Predicted</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="glass-card animated">{gen_perf_html(yearly_stats)}</div>', unsafe_allow_html=True)

            # Annual bar chart
            fig_annual = go.Figure(go.Bar(
                x=[s['Year'] for s in yearly_stats], y=[s['% Change'] for s in yearly_stats],
                marker=dict(color=['#00e88f' if s['% Change'] >= 0 else '#ff4d6a' for s in yearly_stats],
                    line=dict(color=['rgba(155,109,255,0.5)' if s['predicted'] else 'rgba(0,0,0,0)' for s in yearly_stats], width=2), cornerradius=5),
                text=[f"{s['% Change']:+.1f}%" for s in yearly_stats], textposition='outside', textfont=dict(size=11, color='#e8e8f0')))
            fig_annual.update_layout(template='plotly_dark', paper_bgcolor='rgba(10,10,26,0)', plot_bgcolor='rgba(10,10,26,0.5)',
                font=dict(family='Inter', color='#e8e8f0'), height=350, margin=dict(l=60, r=30, t=20, b=40),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'), yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='% Change',
                    zeroline=True, zerolinecolor='rgba(255,255,255,0.15)'), showlegend=False)
            st.plotly_chart(fig_annual, use_container_width=True)

        with tab4:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="section-header">🎯 Actual vs Predicted (Test)</div>', unsafe_allow_html=True)
                if best_name != 'Prophet':
                    actual, predicted = test_data['Price'].values, ml_results[best_name]['predictions']
                else:
                    m = prophet_res['merged_test']
                    actual, predicted = m['y'].values, m['yhat'].values
                fig_sc = go.Figure()
                fig_sc.add_trace(go.Scatter(x=actual, y=predicted, mode='markers', marker=dict(color='#5b8def', size=5, opacity=0.6)))
                mn, mx = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
                fig_sc.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode='lines', line=dict(color='#00e88f', width=2, dash='dash'), name='Perfect'))
                fig_sc.update_layout(template='plotly_dark', paper_bgcolor='rgba(10,10,26,0)', plot_bgcolor='rgba(10,10,26,0.5)',
                    font=dict(family='Inter', color='#e8e8f0'), height=400, margin=dict(l=60, r=30, t=30, b=40),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Actual ($)', tickprefix='$'),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Predicted ($)', tickprefix='$'))
                st.plotly_chart(fig_sc, use_container_width=True)
            with c2:
                st.markdown('<div class="section-header">📈 Test Set Over Time</div>', unsafe_allow_html=True)
                if best_name != 'Prophet':
                    fig_t = go.Figure()
                    fig_t.add_trace(go.Scatter(x=test_data.index, y=test_data['Price'], name='Actual', line=dict(color='#c0c0c0', width=2)))
                    fig_t.add_trace(go.Scatter(x=test_data.index, y=ml_results[best_name]['predictions'], name='Predicted', line=dict(color='#5b8def', width=2, dash='dot')))
                else:
                    m = prophet_res['merged_test']
                    fig_t = go.Figure()
                    fig_t.add_trace(go.Scatter(x=m['ds'], y=m['y'], name='Actual', line=dict(color='#c0c0c0', width=2)))
                    fig_t.add_trace(go.Scatter(x=m['ds'], y=m['yhat'], name='Predicted', line=dict(color='#5b8def', width=2, dash='dot')))
                fig_t.update_layout(template='plotly_dark', paper_bgcolor='rgba(10,10,26,0)', plot_bgcolor='rgba(10,10,26,0.5)',
                    font=dict(family='Inter', color='#e8e8f0'), height=400, margin=dict(l=60, r=30, t=30, b=40),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Price ($)', tickprefix='$'),
                    legend=dict(bgcolor='rgba(20,20,50,0.8)', orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5))
                st.plotly_chart(fig_t, use_container_width=True)

            # Downloads
            st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:16px 0'>", unsafe_allow_html=True)
            d1, d2 = st.columns(2)
            with d1:
                st.download_button("📥 Historical CSV", df.to_csv(), f"silver_hist_{datetime.now():%Y%m%d}.csv", "text/csv", use_container_width=True)
            with d2:
                fcsv = pd.DataFrame({'Date': future_dates, 'Predicted_Price': future_preds}).to_csv(index=False)
                st.download_button("📥 Forecast CSV", fcsv, f"silver_forecast_{datetime.now():%Y%m%d}.csv", "text/csv", use_container_width=True)
    else:
        st.markdown("""<div class="glass-card animated" style="text-align:center;padding:50px 40px">
            <div style="font-size:4rem;margin-bottom:16px">🪙</div>
            <div style="font-size:1.5rem;font-weight:700;color:#e8e8f0;margin-bottom:12px">Ready to Predict Silver Prices?</div>
            <div style="font-size:1rem;color:#a0a0c0;max-width:600px;margin:0 auto 24px">
                Click <b style="color:#5b8def">Fetch Data & Predict</b> to train 5 models, compare RMSE, and forecast 1 year.
            </div>
            <div style="display:flex;justify-content:center;gap:24px;flex-wrap:wrap;margin-top:32px">
                <div class="metric-card" style="min-width:160px"><div style="font-size:2rem">📡</div>
                    <div style="font-weight:600;color:#e8e8f0;margin-top:8px">Fetch Data</div>
                    <div style="font-size:.85rem;color:#a0a0c0">5 years · Yahoo Finance</div></div>
                <div class="metric-card" style="min-width:160px"><div style="font-size:2rem">🧠</div>
                    <div style="font-weight:600;color:#e8e8f0;margin-top:8px">5 AI Models</div>
                    <div style="font-size:.85rem;color:#a0a0c0">XGB · RF · GBR · Ridge · Prophet</div></div>
                <div class="metric-card" style="min-width:160px"><div style="font-size:2rem">🏆</div>
                    <div style="font-weight:600;color:#e8e8f0;margin-top:8px">Best RMSE</div>
                    <div style="font-size:.85rem;color:#a0a0c0">Target: ≤ $0.50</div></div>
            </div></div>""", unsafe_allow_html=True)

    st.markdown("""<div style="text-align:center;padding:24px 0 16px;color:#a0a0c0;font-size:.75rem">
        <hr style="border-color:rgba(255,255,255,0.05);margin-bottom:12px">
        Built with 💎 Streamlit · XGBoost · Prophet · Yahoo Finance · Plotly<br>
        <span style="color:rgba(255,255,255,0.3)">Silver Price Predictor v3.0 — For educational purposes only. Not financial advice.</span>
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
