# download_data.py

import yfinance as yf
import os

# Define the companies and their corresponding Yahoo Finance tickers
COMPANIES = {
    'APPLE': 'AAPL',
    'GOOGLE': 'GOOGL',
    'DRREDDY.BO': 'DRREDDY.BO',  # Ensure correct ticker
    'ASHOKLEY.NS': 'ASHOKLEY.NS',  # Ensure correct ticker
    'EMBASSY.BO': 'EMBASSY.BO',  # Ensure correct ticker
    'RADIOCITY.BO': 'RADIOCITY.BO',  # Ensure correct ticker

}

# Define the period for data (1 year up to the current date)
period = '1y'

# Ensure the data directory exists
os.makedirs('data', exist_ok=True)

for company, ticker in COMPANIES.items():
    print(f"Downloading data for {company} ({ticker})...")
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist.empty:
            print(f"No data found for {ticker}. Please check the ticker symbol.")
            continue
        hist.reset_index(inplace=True)
        filename = f'data/{company}_last_year_data.csv'
        hist.to_csv(filename, index=False)
        print(f"Data saved to {filename}\n")
    except Exception as e:
        print(f"Error downloading data for {ticker}: {e}\n")
