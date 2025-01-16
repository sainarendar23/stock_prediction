import matplotlib
matplotlib.use('Agg')  # Use a non-GUI backend for Flask compatibility

from flask import Flask, render_template, request
import fetch_data as dp
from tensorflow.keras.models import load_model
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)

COMPANIES = {
    'APPLE': 'data/AAPL_last_year_data.csv',
    'GOOGLE': 'data/GOOGL_last_year_data.csv',
    'DRREDDY.BO': 'data/DRREDDY.BO_last_year_data.csv',
    'ASHOKLEY.NS': 'data/ASHOKLEY.NS_last_year_data.csv',
    'EMBASSY.BO': 'data/EMBASSY.BO_last_year_data.csv',
    'RADIOCITY.BO': 'data/RADIOCITY.BO_last_year_data.csv',
}

def sanitize_filename(name):
    return name.replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")

gru_models = {}
xgb_models = {}
scalers = {}

# Load models and scalers
for company in COMPANIES.keys():
    sanitized_name = sanitize_filename(company)
    
    gru_model_path = f'models/gru_{sanitized_name}_model.h5'
    xgb_model_path = f'models/xgb_{sanitized_name}_model.json'
    scaler_path = f'models/scaler_{sanitized_name}.pkl'
    
    try:
        if os.path.exists(gru_model_path):
            gru_models[company] = load_model(gru_model_path)
        if os.path.exists(xgb_model_path):
            xgb_model = XGBRegressor()
            xgb_model.load_model(xgb_model_path)
            xgb_models[company] = xgb_model
        if os.path.exists(scaler_path):
            scalers[company] = joblib.load(scaler_path)
    except Exception as e:
        print(f"Error loading model or scaler for {company}: {e}")

def predict_next_month(gru_model, last_sequence, scaler, days=30):
    """
    Predict the next 30 days using the GRU model.
    """
    predictions = []
    sequence = last_sequence.copy()

    for _ in range(days):
        if sequence.ndim == 2:
            sequence = np.expand_dims(sequence, axis=0)
        
        # GRU prediction
        gru_pred = gru_model.predict(sequence)
        
        # Inverse transform the predicted value
        pred_scaled = np.zeros(scaler.scale_.shape[0])
        pred_scaled[3] = gru_pred[0, 0]  # Assuming 'Close' is the 4th feature
        pred_actual = scaler.inverse_transform([pred_scaled])[0][3]
        predictions.append(pred_actual)

        # Update the sequence with the predicted value
        new_close_scaled = scaler.transform([[0, 0, 0, gru_pred[0, 0], 0, 0, 0, 0, 0, 0]])[0][3]
        sequence = np.roll(sequence, shift=-1, axis=1)
        sequence[0, -1, 3] = new_close_scaled


    return predictions

@app.route('/', methods=['GET', 'POST'])
def index():
    company = None
    plot_url = None

    if request.method == 'POST':
        company = request.form.get('company')
        if company in COMPANIES:
            try:
                # Load data and prepare for prediction
                df = pd.read_csv(COMPANIES[company])
                df['Date'] = pd.to_datetime(df['Date'], utc=True)
                df.set_index('Date', inplace=True)
                original_close = df['Close']

                # Prepare the last sequence for prediction
                _, _, scaler = dp.prepare_data(COMPANIES[company], 60)
                last_sequence = scaler.transform(df.iloc[-60:].values)

                print("Last sequence shape:", last_sequence.shape)

                # Predict next 30 days
                predictions = predict_next_month(
                    gru_models[company],
                    last_sequence,
                    scalers[company],
                    days=30
                )
                print("Predictions:", predictions)


                # Generate future dates for predictions
                last_date = df.index[-1]
                future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)

                # Prepare the DataFrame for predictions
                prediction_df = pd.DataFrame({'Date': future_dates, 'Predicted Close': predictions})
                prediction_df.set_index('Date', inplace=True)

                # Plotting
                plt.figure(figsize=(12, 6))
                plt.plot(original_close, label='Actual Close Price', color='blue')
                plt.plot(prediction_df['Predicted Close'], label='Predicted Close Price (Next 30 Days)', linestyle='--', color='red')
                plt.xlabel('Date')
                plt.ylabel('Price')
                plt.title(f'{company} Stock Price Prediction')
                plt.legend()

                # Save the plot to a PNG
                buf = io.BytesIO()
                plt.savefig(buf, format='png')
                buf.seek(0)
                image_png = buf.getvalue()
                buf.close()
                plot_url = base64.b64encode(image_png).decode('utf8')
                plt.close()

            except Exception as e:
                print(f"Error during prediction for {company}: {e}")

    return render_template('index.html', plot_url=plot_url, companies=COMPANIES.keys())

if __name__ == '__main__':
    app.run(debug=True)
