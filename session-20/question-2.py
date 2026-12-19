"""
Resample the series to quarterly totals with resample('QS').sum() and save it as 'flights_quarterly.csv'. Plot the monthly series with its 12-month rolling mean and an ewm(span=12).mean() smoothing line in 'flights_smoothing.png', with a legend and axis labels.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


df = sns.load_dataset("flights")
df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str), format="%Y-%b")
passengers = df.set_index("date")["passengers"]

quarterly = passengers.resample("QS").sum()
quarterly.to_csv("flights_quarterly.csv")
print(quarterly.head())

rolling_12 = passengers.rolling(12).mean()
ewm_12 = passengers.ewm(span=12).mean()

plt.figure(figsize=(10, 5))
plt.plot(passengers, label="Monthly Passengers", alpha=0.6)
plt.plot(rolling_12, label="12-Month Rolling Mean", linewidth=2)
plt.plot(ewm_12, label="EWM (span=12)", linewidth=2)
plt.title("Flights Passengers Smoothing")
plt.xlabel("Date")
plt.ylabel("Passengers")
plt.legend()
plt.tight_layout()
plt.savefig("flights_smoothing.png")
plt.close()
