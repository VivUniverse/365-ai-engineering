import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# eda = Explanatory Data Analysis

df = pd.read_csv("housing.csv")

print(df)
print()
print(df.head())
print()
print(df.shape)
print(df.isnull().sum())
print()
print(df["total_bedrooms"].describe())
df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
print()
print(df.isnull().sum())
print(pd.get_dummies(df["ocean_proximity"]))
print()
print(df["ocean_proximity"].head(100))
print()
print(df["ocean_proximity"].unique())
df = pd.concat([df, pd.get_dummies(df["ocean_proximity"])], axis=1)
df = df.drop("ocean_proximity", axis=1)
print()
print(df.head())
print(df.shape)
print()
print(df.columns.tolist())
print()
print(df.describe())
print()
print(df.dtypes)
print()
df["total_rooms"] = df["total_rooms"].clip(upper=5698.38)
print(df["total_rooms"].describe())
print()
print(df.describe())
print()
print(df["households"].describe())
df["households"] = df["households"].clip(upper=931.5)
print()
print(df["households"].describe())
print()
print(df[df["median_house_value"] == 500001].shape[0])
print()
print(df["median_income"].describe())
print()
print(df[df["median_income"] == 15.000100].shape[0])
print()
df["median_income"] = df["median_income"].clip(upper=8.013025)
print(df["median_income"].describe())
print()
print(df[df["median_house_value"] != 500001].shape[0])
print()
df = df[df["median_house_value"] != 500001]
print(df.shape)

X = df.drop("median_house_value", axis=1)
Y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

print()
print()
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

print()
model = LinearRegression()
model.fit(X_train, y_train)
prediction = model.predict(X_test)

print(f"Prediction: {prediction}")
print(y_test)

mae = mean_absolute_error(y_test, prediction)
rmse = np.sqrt(mean_squared_error(y_test, prediction))

print("\n")
print(f"MAE: {mae}")
print(f"RMSE: {rmse}")
print()
print(df["median_house_value"].describe())
