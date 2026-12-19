"""
Split the series at the first 120 months for training. Fit AR(2), MA(2) and ARMA(1,1) with statsmodels ARIMA on the log-differenced series and ARIMA(1,1,1) on the log series, forecast 24 months, and save 'arima_compare.csv' with each model's test RMSE in passengers. Hint: rebuild levels with np.exp(last_log + np.cumsum(forecast)). Constraint: no auto-ARIMA library.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error


df = sns.load_dataset("flights")
df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str), format="%Y-%b")
passengers = df.set_index("date")["passengers"].astype(float)
passengers.index.freq = "MS"

train = passengers.iloc[:120]
test = passengers.iloc[120:]

log_train = np.log(train)
log_diff_train = log_train.diff().dropna()
last_log = log_train.iloc[-1]

rows = []
for name, order in [("AR(2)", (2, 0, 0)), ("MA(2)", (0, 0, 2)), ("ARMA(1,1)", (1, 0, 1))]:
    fit = ARIMA(log_diff_train, order=order).fit()
    fc_diff = fit.forecast(steps=len(test))
    pred_passengers = np.exp(last_log + np.cumsum(fc_diff))
    rmse = float(np.sqrt(mean_squared_error(test.to_numpy(), pred_passengers)))
    rows.append({"model": name, "test_RMSE": rmse})

arima_fit = ARIMA(log_train, order=(1, 1, 1)).fit()
fc_log = arima_fit.forecast(steps=len(test))
pred_arima = np.exp(fc_log)
rmse_arima = float(np.sqrt(mean_squared_error(test.to_numpy(), pred_arima)))
rows.append({"model": "ARIMA(1,1,1)", "test_RMSE": rmse_arima})

result = pd.DataFrame(rows)
result.to_csv("arima_compare.csv", index=False)
print(result)
