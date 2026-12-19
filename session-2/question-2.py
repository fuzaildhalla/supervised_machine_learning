"""
Encode the imputed training columns: `OrdinalEncoder` with an explicit category order for condition_grade (Unknown, Poor, Fair, Good, Excellent), and `OneHotEncoder(handle_unknown='ignore')` for brand, fuel and city. Create a 3-class price_band target with `pd.qcut`, encode it with `LabelEncoder`, and print `classes_`. Save the result as 'bike_encoded_train.csv'.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, LabelEncoder


df = pd.read_csv("bike_listings_raw.csv")
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

train_imputed = train_df.copy()

km_imputer = SimpleImputer(strategy="median")
age_imputer = SimpleImputer(strategy="mean")
brand_imputer = SimpleImputer(strategy="most_frequent")
grade_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")

train_imputed[["km_driven"]] = km_imputer.fit_transform(train_df[["km_driven"]])
train_imputed[["age_years"]] = age_imputer.fit_transform(train_df[["age_years"]])
train_imputed[["brand"]] = brand_imputer.fit_transform(train_df[["brand"]])
train_imputed[["condition_grade"]] = grade_imputer.fit_transform(train_df[["condition_grade"]])

grade_order = [["Unknown", "Poor", "Fair", "Good", "Excellent"]]
ord_encoder = OrdinalEncoder(categories=grade_order)
grade_encoded = ord_encoder.fit_transform(train_imputed[["condition_grade"]])

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
cat_cols = ["brand", "fuel", "city"]
ohe_encoded = ohe.fit_transform(train_imputed[cat_cols])
ohe_df = pd.DataFrame(ohe_encoded, columns=ohe.get_feature_names_out(cat_cols), index=train_imputed.index)

price_band = pd.qcut(train_imputed["price_inr"], q=3, labels=["Low", "Medium", "High"])
le = LabelEncoder()
price_band_encoded = le.fit_transform(price_band)
print("classes_:", le.classes_)

result = pd.concat([
    train_imputed[["km_driven", "age_years"]],
    pd.DataFrame(grade_encoded, columns=["condition_grade"], index=train_imputed.index),
    ohe_df,
    train_imputed[["price_inr"]],
], axis=1)
result["price_band"] = price_band_encoded

result.to_csv("bike_encoded_train.csv", index=False)
