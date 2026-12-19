"""
Combine everything into one `ColumnTransformer` that imputes and encodes the numeric and categorical columns together. Fit it on the training rows, transform both sets, and save 'bike_prep_train.csv' and 'bike_prep_test.csv', each with price_inr and price_band kept. Check that neither file has a missing value.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


df = pd.read_csv("bike_listings_raw.csv")
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_band, bins = pd.qcut(train_df["price_inr"], q=3, labels=["Low", "Medium", "High"], retbins=True)
bins[0] = -np.inf
bins[-1] = np.inf
test_band = pd.cut(test_df["price_inr"], bins=bins, labels=["Low", "Medium", "High"])

le = LabelEncoder()
train_band_encoded = le.fit_transform(train_band)
test_band_encoded = le.transform(test_band)

grade_order = [["Unknown", "Poor", "Fair", "Good", "Excellent"]]

grade_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("encoder", OrdinalEncoder(categories=grade_order))
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("km_driven", SimpleImputer(strategy="median"), ["km_driven"]),
    ("age_years", SimpleImputer(strategy="mean"), ["age_years"]),
    ("condition_grade", grade_pipe, ["condition_grade"]),
    ("cat", cat_pipe, ["brand", "fuel", "city"])
])

feature_cols = ["km_driven", "age_years", "condition_grade", "brand", "fuel", "city"]
X_train_prep = preprocessor.fit_transform(train_df[feature_cols])
X_test_prep = preprocessor.transform(test_df[feature_cols])

col_names = preprocessor.get_feature_names_out()

train_out = pd.DataFrame(X_train_prep, columns=col_names, index=train_df.index)
train_out["price_inr"] = train_df["price_inr"]
train_out["price_band"] = train_band_encoded

test_out = pd.DataFrame(X_test_prep, columns=col_names, index=test_df.index)
test_out["price_inr"] = test_df["price_inr"]
test_out["price_band"] = test_band_encoded

train_out.to_csv("bike_prep_train.csv", index=False)
test_out.to_csv("bike_prep_test.csv", index=False)

print("Missing values in bike_prep_train.csv:", int(train_out.isna().sum().sum()))
print("Missing values in bike_prep_test.csv:", int(test_out.isna().sum().sum()))
