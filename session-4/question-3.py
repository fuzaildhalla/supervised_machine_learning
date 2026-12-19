"""
Load 'bike_prep_train.csv' and 'bike_prep_test.csv' from your preprocessing work, and find outliers in km_driven using the IQR rule (1.5 x IQR) and the Z-score rule (absolute z above 3), printing the count from each. Cap values at the IQR fences computed on the training rows, apply the same fences to the test rows, and save 'bike_capped_train.csv' and 'bike_capped_test.csv'. Hint: if you missed the last session, generate 400 listings with age_years, km_driven (8 values above 250000) and price_inr first.
"""

import pandas as pd


train_df = pd.read_csv("bike_prep_train.csv")
test_df = pd.read_csv("bike_prep_test.csv")

col = "km_driven__km_driven"

q1 = train_df[col].quantile(0.25)
q3 = train_df[col].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

iqr_outliers = ((train_df[col] < lower) | (train_df[col] > upper)).sum()

mean = train_df[col].mean()
std = train_df[col].std()
z_scores = (train_df[col] - mean) / std
z_outliers = (z_scores.abs() > 3).sum()

print("IQR outliers (train):", int(iqr_outliers))
print("Z-score outliers (train):", int(z_outliers))

train_capped = train_df.copy()
test_capped = test_df.copy()

train_capped[col] = train_capped[col].clip(lower=lower, upper=upper)
test_capped[col] = test_capped[col].clip(lower=lower, upper=upper)

train_capped.to_csv("bike_capped_train.csv", index=False)
test_capped.to_csv("bike_capped_test.csv", index=False)
