"""
Scale km_driven and age_years twice, with `StandardScaler` and with `MinMaxScaler`, fitting on the training rows only. Save a 2 x 3 grid of histograms (raw, standardised, min-max) as 'scaling_compare.png', and print the mean, standard deviation, minimum and maximum of each scaled version.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler


train_df = pd.read_csv("bike_capped_train.csv")
test_df = pd.read_csv("bike_capped_test.csv")

cols = ["km_driven__km_driven", "age_years__age_years"]

std_scaler = StandardScaler()
mm_scaler = MinMaxScaler()

train_std = std_scaler.fit_transform(train_df[cols])
test_std = std_scaler.transform(test_df[cols])

train_mm = mm_scaler.fit_transform(train_df[cols])
test_mm = mm_scaler.transform(test_df[cols])

fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for i, col in enumerate(cols):
    axes[i, 0].hist(train_df[col], bins=20)
    axes[i, 0].set_title(f"{col} (raw)")

    axes[i, 1].hist(train_std[:, i], bins=20)
    axes[i, 1].set_title(f"{col} (standardised)")

    axes[i, 2].hist(train_mm[:, i], bins=20)
    axes[i, 2].set_title(f"{col} (min-max)")

    print(f"{col} StandardScaler -> mean: {train_std[:, i].mean():.4f}, std: {train_std[:, i].std():.4f}, min: {train_std[:, i].min():.4f}, max: {train_std[:, i].max():.4f}")
    print(f"{col} MinMaxScaler   -> mean: {train_mm[:, i].mean():.4f}, std: {train_mm[:, i].std():.4f}, min: {train_mm[:, i].min():.4f}, max: {train_mm[:, i].max():.4f}")

plt.tight_layout()
plt.savefig("scaling_compare.png")
plt.close()
