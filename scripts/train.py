import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from xgboost import XGBRegressor


# -----------------------------------
# LOAD DATASET
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(BASE_DIR, "data", "dataset.csv")
df = pd.read_csv(csv_path)

print("\nORIGINAL DATASET")
print(df.head())


# -----------------------------------
# CLEAN PRICE COLUMN
# -----------------------------------
def convert_price(price):

    if pd.isnull(price):
        return None

    price = str(price)

    if "Crore" in price:

        value = float(
            price.replace("Crore", "").strip()
        )

        return value * 10000000

    elif "Lakh" in price:

        value = float(
            price.replace("Lakh", "").strip()
        )

        return value * 100000

    else:
        return None


df["Price"] = df["Price"].apply(
    convert_price
)


# -----------------------------------
# CLEAN BEDROOMS
# -----------------------------------
df["Bedrooms"] = (
    df["Bedrooms"]
    .astype(str)
    .str.replace(" Beds", "")
)

df["Bedrooms"] = pd.to_numeric(
    df["Bedrooms"],
    errors="coerce"
)


# -----------------------------------
# CLEAN BATHROOMS
# -----------------------------------
df["Bathrooms"] = (
    df["Bathrooms"]
    .astype(str)
    .str.replace(" Baths", "")
)

df["Bathrooms"] = pd.to_numeric(
    df["Bathrooms"],
    errors="coerce"
)


# -----------------------------------
# CLEAN AREA
# -----------------------------------
def convert_area(area):

    if pd.isnull(area):
        return None

    area = str(area)

    if "Kanal" in area:

        value = float(
            area.replace("Kanal", "").strip()
        )

        return value * 20

    elif "Marla" in area:

        value = float(
            area.replace("Marla", "").strip()
        )

        return value

    else:
        return None


df["Area"] = df["Area"].apply(
    convert_area
)


# -----------------------------------
# REMOVE ROWS WITH MISSING PRICE
# -----------------------------------
df.dropna(
    subset=["Price"],
    inplace=True
)

print("\nCLEANED DATASET")
print(df.head())


# -----------------------------------
# FEATURES & TARGET
# -----------------------------------
X = df.drop(columns=[
    "Price",
    "Built_in_Year",
    "Parking_Space"
])

y = df["Price"]


# -----------------------------------
# COLUMN TYPES
# -----------------------------------
numerical_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_cols = X.select_dtypes(
    include=["object", "string"]
).columns


# -----------------------------------
# PREPROCESSING
# -----------------------------------
numerical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[

        (
            "num",
            numerical_transformer,
            numerical_cols
        ),

        (
            "cat",
            categorical_transformer,
            categorical_cols
        )
    ]
)


# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42
)


# -----------------------------------
# MODELS
# -----------------------------------
models = {

    "Linear Regression":
        LinearRegression(),

    "Decision Tree":
        DecisionTreeRegressor(
            random_state=42
        ),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            random_state=42
        ),

    "XGBoost":
        XGBRegressor(
            random_state=42,
            verbosity=0
        )
}


best_r2 = -999999

best_pipeline = None

best_model_name = ""

results = []


print("\nMODEL TRAINING\n")


# -----------------------------------
# TRAIN ALL MODELS
# -----------------------------------
for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),

            (
                "model",
                model
            )
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    print(f"\n{name}")

    print(f"MAE  : {mae}")

    print(f"MSE  : {mse}")

    print(f"RMSE : {rmse}")

    print(f"R2   : {r2}")

    results.append(

        f"{name}\n"

        f"MAE={mae}\n"

        f"MSE={mse}\n"

        f"RMSE={rmse}\n"

        f"R2={r2}\n"
    )

    # SAVE BEST MODEL
    if r2 > best_r2:

        best_r2 = r2

        best_pipeline = pipeline

        best_model_name = name


# -----------------------------------
# SAVE BEST MODEL
# -----------------------------------
model_path = os.path.join(BASE_DIR, "models", "best_model.pkl")
joblib.dump(
    best_pipeline,
    model_path
)


# -----------------------------------
# SAVE RESULTS
# -----------------------------------
results_path = os.path.join(BASE_DIR, "models", "model_results.txt")
with open(
        results_path,
        "w"
) as f:

    f.write(
        "\n".join(results)
    )


print("\nBEST MODEL:", best_model_name)

print("BEST R2:", best_r2)

print("\nMODEL SAVED")