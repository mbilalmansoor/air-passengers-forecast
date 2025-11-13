import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore")  # suppress all other warnings

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error

# -------------------- Load and preprocess data --------------------
df = pd.read_csv("AirPassengers.csv")
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)
df['#Passengers'] = df['#Passengers'].astype(int)

# -------------------- Train-test split --------------------
train = df.iloc[:-12]   # all except last 12 months
test = df.iloc[-12:]    # last 12 months

# -------------------- Fit Auto ARIMA --------------------
model = auto_arima(
    train['#Passengers'],
    seasonal=True,
    m=12,
    d=None, D=1,
    trace=False,
    error_action='ignore',
    suppress_warnings=True,
    stepwise=True
)

# -------------------- Show ARIMA model summary --------------------
print("\n------ Auto ARIMA Model Summary ------")
print(model.summary())

# -------------------- Forecast for test period --------------------
n_test = len(test)
forecast_test, conf_int_test = model.predict(n_periods=n_test, return_conf_int=True)

forecast_test_df = pd.DataFrame({
    'Forecast': forecast_test,
    'Lower CI': conf_int_test[:, 0],
    'Upper CI': conf_int_test[:, 1]
}, index=test.index)

# -------------------- Evaluate model --------------------
mse = mean_squared_error(test['#Passengers'], forecast_test)
rmse = mse**0.5
print("\nTest MSE:", mse)
print("Test RMSE:", rmse)

# -------------------- Forecast future 24 months --------------------
model.update(df['#Passengers'])  # fit on full dataset
n_future = 24
future_forecast, future_conf_int = model.predict(n_periods=n_future, return_conf_int=True)

future_index = pd.date_range(df.index[-1] + pd.offsets.MonthBegin(), periods=n_future, freq='MS')
future_df = pd.DataFrame({
    'Forecast': future_forecast,
    'Lower CI': future_conf_int[:, 0],
    'Upper CI': future_conf_int[:, 1]
}, index=future_index)

# -------------------- Combine historical, test forecast, future forecast --------------------
combined_df = pd.concat([
    df.rename(columns={'#Passengers': 'Actual'}),
    forecast_test_df.rename(columns={'Forecast': 'Forecast_Test', 'Lower CI':'LowerCI_Test', 'Upper CI':'UpperCI_Test'}),
    future_df.rename(columns={'Forecast': 'Forecast_Future', 'Lower CI':'LowerCI_Future', 'Upper CI':'UpperCI_Future'})
], axis=1)

# Save combined CSV
# Save combined CSV with Month as a column
combined_df.to_csv("air_passengers_forecast.csv", index=True, index_label='Month')


# -------------------- Plot --------------------
sns.set_style("whitegrid")
plt.figure(figsize=(14, 7))

# Historical data
plt.plot(df.index, df['#Passengers'], label='Historical', marker='o')

# Test forecast
plt.plot(forecast_test_df.index, forecast_test_df['Forecast'], label='Test Forecast', marker='o', color='red')
plt.fill_between(forecast_test_df.index, forecast_test_df['Lower CI'], forecast_test_df['Upper CI'], color='pink', alpha=0.3)

# Future forecast
plt.plot(future_df.index, future_df['Forecast'], label='Future Forecast', marker='o', color='green')
plt.fill_between(future_df.index, future_df['Lower CI'], future_df['Upper CI'], color='lightgreen', alpha=0.3)

plt.title("Air Passengers Forecast (Auto ARIMA)")
plt.xlabel("Date")
plt.ylabel("Number of Passengers")
plt.legend()
plt.tight_layout()
plt.savefig("air_passengers_forecast.png")
plt.show()
