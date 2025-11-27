import math
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from textblob import TextBlob
from datetime import date, datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# -----------------------------------------------------------------------------
# Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(page_title="ProTrader Terminal", page_icon="📈", layout="wide")

# Custom CSS for "Pro" look
st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #333;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #0e1117;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #262730;
        border-bottom: 2px solid #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data Functions
# -----------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def fetch_data(ticker, start, end):
    try:
        df = yf.download(ticker, start=start, end=end)
        if df.empty: return None
        # Fix MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.reset_index(inplace=True)
        return df
    except Exception:
        return None

@st.cache_data(ttl=3600)
def fetch_fundamentals(ticker):
    try:
        stock = yf.Ticker(ticker)
        return stock.info, stock.news
    except:
        return None, None

def calculate_metrics(df):
    # Daily Returns
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Cumulative Return
    cumulative_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1
    
    # Volatility (Annualized)
    volatility = df['Daily_Return'].std() * np.sqrt(252)
    
    # Sharpe Ratio (Assuming 2% Risk Free Rate)
    rf_rate = 0.02
    sharpe = (df['Daily_Return'].mean() * 252 - rf_rate) / (df['Daily_Return'].std() * np.sqrt(252))
    
    # Max Drawdown
    roll_max = df['Close'].cummax()
    drawdown = df['Close'] / roll_max - 1.0
    max_drawdown = drawdown.min()
    
    return cumulative_return, volatility, sharpe, max_drawdown

def detect_patterns(df):
    # Simple logic for Doji and Hammer
    patterns = []
    for i in range(1, len(df)):
        open_p = df['Open'].iloc[i]
        close_p = df['Close'].iloc[i]
        high_p = df['High'].iloc[i]
        low_p = df['Low'].iloc[i]
        
        body = abs(close_p - open_p)
        total_range = high_p - low_p
        
        # Doji: Body is very small (< 3% of range)
        if total_range > 0 and body <= 0.03 * total_range:
            patterns.append((df['Date'].iloc[i], "Doji"))
            
        # Hammer: Small body, long lower wick (2x body), small upper wick
        lower_wick = min(open_p, close_p) - low_p
        upper_wick = high_p - max(open_p, close_p)
        if body > 0 and lower_wick >= 2 * body and upper_wick <= body:
            patterns.append((df['Date'].iloc[i], "Hammer"))
            
    return pd.DataFrame(patterns, columns=['Date', 'Pattern'])

def analyze_sentiment(news_data):
    if not news_data: return 0, []
    
    headlines = []
    total_polarity = 0
    count = 0
    
    for item in news_data[:10]: # Analyze last 10 news items
        title = item.get('title', '')
        blob = TextBlob(title)
        polarity = blob.sentiment.polarity
        total_polarity += polarity
        headlines.append({'Title': title, 'Score': round(polarity, 2)})
        count += 1
        
    avg_polarity = total_polarity / count if count > 0 else 0
    return avg_polarity, pd.DataFrame(headlines)

# -----------------------------------------------------------------------------
# Deep Learning (LSTM)
# -----------------------------------------------------------------------------
@st.cache_resource
def train_lstm(data, look_back=60):
    df_close = data.filter(['Close']).values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df_close)
    
    training_len = int(len(scaled_data) * 0.95)
    train_data = scaled_data[0:training_len, :]
    
    x_train, y_train = [], []
    for i in range(look_back, len(train_data)):
        x_train.append(train_data[i-look_back:i, 0])
        y_train.append(train_data[i, 0])
        
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
    
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(x_train, y_train, batch_size=32, epochs=3, verbose=0)
    
    return model, scaler

def predict_lstm(model, scaler, data, look_back=60, days=7):
    # Predict future
    last_days = data.filter(['Close']).values[-look_back:]
    last_days_scaled = scaler.transform(last_days)
    current_batch = last_days_scaled.reshape((1, look_back, 1))
    predictions = []
    
    for _ in range(days):
        pred = model.predict(current_batch, verbose=0)[0]
        predictions.append(pred[0])
        current_pred_reshaped = pred.reshape((1, 1, 1))
        current_batch = np.append(current_batch[:, 1:, :], current_pred_reshaped, axis=1)
        
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

# -----------------------------------------------------------------------------
# Main App Layout
# -----------------------------------------------------------------------------

# Sidebar
st.sidebar.title("🎛️ Control Panel")
ticker = st.sidebar.text_input("Ticker Symbol", "NVDA").upper()
start_date = st.sidebar.date_input("Start Date", date(2022, 1, 1))
end_date = st.sidebar.date_input("End Date", date.today())
run_btn = st.sidebar.button("Analyze Stock")

if run_btn:
    with st.spinner(f"Crunching numbers for {ticker}..."):
        df = fetch_data(ticker, start_date, end_date)
        info, news = fetch_fundamentals(ticker)
        
    if df is None or len(df) < 60:
        st.error("Data not found or insufficient history for analysis.")
    else:
        # Calculate Technicals
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['Upper_Band'] = df['SMA_20'] + (df['Close'].rolling(window=20).std() * 2)
        df['Lower_Band'] = df['SMA_20'] - (df['Close'].rolling(window=20).std() * 2)
        
        # Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["🏛️ Executive Dashboard", "📉 Advanced Charts", "🧠 Sentiment & Patterns", "🔮 AI Forecast"])
        
        # --- TAB 1: Executive Dashboard ---
        with tab1:
            cum_ret, vol, sharpe, max_dd = calculate_metrics(df)
            
            # Metrics Row
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Current Price", f"${df['Close'].iloc[-1]:.2f}", f"{df['Close'].pct_change().iloc[-1]*100:.2f}%")
            c2.metric("Sharpe Ratio", f"{sharpe:.2f}", help=">1 is good, >2 is very good")
            c3.metric("Volatility (Ann.)", f"{vol*100:.1f}%")
            c4.metric("Max Drawdown", f"{max_dd*100:.1f}%", delta_color="inverse")
            
            st.divider()
            
            # Company Info
            col_info, col_chart = st.columns([1, 2])
            with col_info:
                st.subheader("Company Profile")
                if info:
                    st.write(f"**Sector:** {info.get('sector', 'N/A')}")
                    st.write(f"**Industry:** {info.get('industry', 'N/A')}")
                    st.write(f"**Beta:** {info.get('beta', 'N/A')}")
                    st.write(f"**Summary:** {info.get('longBusinessSummary', '')[:400]}...")
            
            with col_chart:
                st.subheader("Performance vs Start")
                norm_df = df.copy()
                norm_df['Normalized'] = norm_df['Close'] / norm_df['Close'].iloc[0] * 100
                fig_norm = px.line(norm_df, x='Date', y='Normalized', title="Normalized Return (Base=100)")
                fig_norm.update_layout(template="plotly_dark", height=300)
                st.plotly_chart(fig_norm, use_container_width=True)

        # --- TAB 2: Advanced Technicals ---
        with tab2:
            st.subheader("Institutional Charting")
            
            # Main Candlestick with Bollinger Bands
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
            
            # Candles
            fig.add_trace(go.Candlestick(x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='Price'), row=1, col=1)
            
            # Bollinger Bands
            fig.add_trace(go.Scatter(x=df['Date'], y=df['Upper_Band'], line=dict(color='rgba(255, 255, 255, 0.3)'), name='Upper BB'), row=1, col=1)
            fig.add_trace(go.Scatter(x=df['Date'], y=df['Lower_Band'], line=dict(color='rgba(255, 255, 255, 0.3)'), name='Lower BB', fill='tonexty'), row=1, col=1)
            
            # Volume
            fig.add_trace(go.Bar(x=df['Date'], y=df['Volume'], name='Volume', marker_color='teal'), row=2, col=1)
            
            fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=600, title=f"{ticker} Technical View")
            st.plotly_chart(fig, use_container_width=True)

        # --- TAB 3: Sentiment & Patterns ---
        with tab3:
            s1, s2 = st.columns(2)
            
            with s1:
                st.subheader("📰 News Sentiment AI")
                pol, headlines_df = analyze_sentiment(news)
                
                sentiment_label = "Neutral"
                color = "white"
                if pol > 0.1: 
                    sentiment_label = "Bullish 🐂"
                    color = "green"
                elif pol < -0.1: 
                    sentiment_label = "Bearish 🐻"
                    color = "red"
                
                st.markdown(f"### Score: <span style='color:{color}'>{sentiment_label} ({pol:.2f})</span>", unsafe_allow_html=True)
                st.dataframe(headlines_df, hide_index=True)

            with s2:
                st.subheader("🕯️ Pattern Recognition")
                patterns_df = detect_patterns(df.tail(60)) # Scan last 60 days
                if not patterns_df.empty:
                    st.write("Recent detected patterns:")
                    st.dataframe(patterns_df)
                else:
                    st.info("No significant patterns detected in the last 60 days.")

        # --- TAB 4: AI Forecast ---
        with tab4:
            st.subheader("🤖 LSTM Neural Network Projection")
            
            forecast_days = st.slider("Days to Predict", 7, 30, 14)
            
            if st.button("Train Model & Predict"):
                with st.spinner("Training LSTM Model (This mimics professional quant workflows)..."):
                    model, scaler = train_lstm(df)
                    future_prices = predict_lstm(model, scaler, df, days=forecast_days)
                
                # Plot
                last_date = df['Date'].iloc[-1]
                future_dates = [last_date + timedelta(days=x) for x in range(1, forecast_days+1)]
                
                pred_df = pd.DataFrame({'Date': future_dates, 'Predicted': future_prices.flatten()})
                
                fig_ai = go.Figure()
                fig_ai.add_trace(go.Scatter(x=df['Date'].tail(90), y=df['Close'].tail(90), name='Historical', line=dict(color='cyan')))
                fig_ai.add_trace(go.Scatter(x=pred_df['Date'], y=pred_df['Predicted'], name='AI Forecast', line=dict(color='yellow', dash='dot')))
                
                fig_ai.update_layout(template="plotly_dark", title=f"AI Price Path: Next {forecast_days} Days")
                st.plotly_chart(fig_ai, use_container_width=True)
