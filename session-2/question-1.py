"""
Split the raw data 80/20 with `random_state=42`, then impute using `SimpleImputer`: median for km_driven, mean for age_years, most_frequent for brand and constant 'Unknown' for condition_grade, fitted on the training rows only. Print the row count left by `dropna()` against the 320 imputed training rows.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


df = pd.read_csv("bike_listings_raw.csv")
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_imputed = train_df.copy()
test_imputed = test_df.copy()

km_imputer = SimpleImputer(strategy="median")
age_imputer = SimpleImputer(strategy="mean")
brand_imputer = SimpleImputer(strategy="most_frequent")
grade_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")

train_imputed[["km_driven"]] = km_imputer.fit_transform(train_df[["km_driven"]])
test_imputed[["km_driven"]] = km_imputer.transform(test_df[["km_driven"]])

train_imputed[["age_years"]] = age_imputer.fit_transform(train_df[["age_years"]])
test_imputed[["age_years"]] = age_imputer.transform(test_df[["age_years"]])

train_imputed[["brand"]] = brand_imputer.fit_transform(train_df[["brand"]])
test_imputed[["brand"]] = brand_imputer.transform(test_df[["brand"]])

train_imputed[["condition_grade"]] = grade_imputer.fit_transform(train_df[["condition_grade"]])
test_imputed[["condition_grade"]] = grade_imputer.transform(test_df[["condition_grade"]])

print("Rows left by dropna() (train):", len(train_df.dropna()))
print("Imputed training rows:", len(train_imputed))
