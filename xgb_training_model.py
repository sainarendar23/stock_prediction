# xgb_training_model.py

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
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

time_step = 100  # Number of past days to consider

def sanitize_filename(name):
    return name.replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")

# Ensure the models directory exists
os.makedirs('models', exist_ok=True)

# Train XGBoost model for each company
for company, file_path in COMPANIES.items():
    print(f"Training XGBoost model for {company} using {file_path}...")
    
    # Prepare data
    X, y, scaler = prepare_data(file_path, time_step)
    
    # Reshape X for XGBoost (2D array)
    X_reshaped = X.reshape(X.shape[0], -1)  # Flatten the sequence
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y, test_size=0.2, shuffle=False)

    # Build XGBoost model
    model = XGBRegressor(objective='reg:squarederror')
    model.fit(X_train, y_train)
    
    # Save the model
    sanitized_name = sanitize_filename(company)
    model_filename = f'models/xgb_{sanitized_name}_model.json'
    model.save_model(model_filename)
    print(f"XGBoost model for {company} saved as {model_filename}")

    # Save the scaler
    scaler_filename = f'models/scaler_{sanitized_name}.pkl'
    joblib.dump(scaler, scaler_filename)
    print(f"Scaler for {company} saved as {scaler_filename}\n")
