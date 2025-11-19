# Air Passengers Forecasting with Auto ARIMA

**Forecasting monthly airline passenger numbers to support planning and decision-making.**

![Forecast Plot](air_passengers_forecast.png)

---

## Project Overview

This project demonstrates **time series forecasting** using the Auto ARIMA model on historical airline passenger data. The goal is to:

- Analyze trends and seasonality in monthly passenger counts.  
- Build a predictive model to forecast future demand.  
- Provide actionable insights for airline capacity planning.

---

## Key Features

- Load and preprocess historical monthly passenger data.  
- Visualize trends and seasonality.  
- Split dataset into train/test sets (last 12 months as test).  
- Fit an **Auto ARIMA** model and generate forecasts.  
- Evaluate model accuracy with **RMSE** metrics.  
- Forecast the next 24 months and provide **confidence intervals**.  
- Save results to CSV and produce clear visualizations.

---

## Insights

- The time series exhibits **strong seasonality** (peaks during summer and winter months).  
- Forecasts indicate **steady passenger growth** over the next 24 months.  
- Airline planners can use these forecasts to optimize **crew scheduling and seat allocation**.

---

## Getting Started

### Requirements

- Python 3.10+  
- pandas  
- matplotlib  
- seaborn  
- pmdarima  
- scikit-learn  

Install dependencies via:

```bash
pip install -r requirements.txt
