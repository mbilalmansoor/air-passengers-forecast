# Air Passengers Forecasting with Auto ARIMA

This project forecasts monthly air passengers using the Auto ARIMA model.

## Overview
- Loads historical air passenger data (`AirPassengers.csv`).
- Visualizes the data and checks for stationarity.
- Splits data into train/test sets (last 12 months as test).
- Fits an Auto ARIMA model and forecasts both test and future periods.
- Saves combined historical, test forecast, and future forecast data to CSV.
- Plots results and saves the figure.

## Requirements
- Python 3.10+
- pandas
- matplotlib
- seaborn
- pmdarima
- scikit-learn

You can install required packages with:

```bash
pip install pandas matplotlib seaborn pmdarima scikit-learn
