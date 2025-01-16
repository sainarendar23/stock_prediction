# gru_training_model.py
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense
from fetch_data import prepare_data

# Define the companies and their corresponding CSV files
COMPANIES = {
    'APPLE': 'data/AAPL_last_year_data.csv',
    'GOOGLE': 'data/GOOGL_last_year_data.csv',
    'DRREDDY.BO': 'data/DRREDDY.BO_last_year_data.csv',
    'ASHOKLEY.NS': 'data/ASHOKLEY.NS_last_year_data.csv',
    'EMBASSY.BO': 'data/EMBASSY.BO_last_year_data.csv',
    'RADIOCITY.BO': 'data/RADIOCITY.BO_last_year_data.csv',
}

time_step = 60  # Number of past days to consider

def sanitize_filename(name):
    return name.replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")

# Ensure the models directory exists
os.makedirs('models', exist_ok=True)

# Train GRU model for each company
for company, file_path in COMPANIES.items():
    print(f"Training GRU model for {company} using {file_path}...")
    
    # Prepare data
    X, y, scaler = prepare_data(file_path, time_step)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Build GRU model
    model = Sequential()
    model.add(GRU(units=64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(GRU(units=64))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mean_squared_error')

    # Train the model
    model.fit(X_train, y_train, epochs=50, batch_size=64, validation_data=(X_test, y_test))

    # Save the model
    sanitized_name = sanitize_filename(company)
    model_filename = f'models/gru_{sanitized_name}_model.h5'
    model.save(model_filename)
    print(f"GRU model for {company} saved as {model_filename}")

    # Save the scaler
    scaler_filename = f'models/scaler_{sanitized_name}.pkl'
    joblib.dump(scaler, scaler_filename)
    print(f"Scaler for {company} saved as {scaler_filename}\n")
