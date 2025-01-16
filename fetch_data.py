import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def compute_RSI(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)

    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50)  # Neutral RSI if not enough data
    return rsi

def prepare_data(file_path, time_step):
    try:
        print(f"Reading data from {file_path}...")
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)

        # Feature Engineering: Add technical indicators
        df['MA10'] = df['Close'].rolling(window=10).mean()
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA50'] = df['Close'].rolling(window=50).mean()
        df['RSI'] = compute_RSI(df['Close'], window=14)
        df['EMA'] = df['Close'].ewm(span=20, adjust=False).mean()

        # Fill NaN values resulting from indicators
        df.fillna(method='bfill', inplace=True)

        # Select features for modeling
        features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA20', 'MA50', 'RSI', 'EMA']
        data = df[features]

        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(data)

        X, y = [], []
        for i in range(time_step, len(scaled_data)):
            X.append(scaled_data[i-time_step:i, :])  # Past 'time_step' steps as input
            y.append(scaled_data[i, 3])  # 'Close' is the target (4th column)

        X = np.array(X)
        y = np.array(y)

        print(f"Data prepared successfully. Shape of X: {X.shape}, Shape of y: {y.shape}")
        return X, y, scaler

    except Exception as e:
        print(f"Error preparing data: {e}")
        return None, None, None
