import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# -------------------------------
# CREATE SAMPLE DATA (NO train.csv)
# -------------------------------

np.random.seed(42)

data = pd.DataFrame({
    "OverallQual": np.random.randint(1, 10, 200),
    "GrLivArea": np.random.randint(500, 3000, 200),
    "TotalBsmtSF": np.random.randint(0, 2000, 200),
    "GarageCars": np.random.randint(0, 4, 200),
    "FullBath": np.random.randint(1, 4, 200),
    "Neighborhood": np.random.choice(
        ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst"], 200
    ),
    "SalePrice": np.random.randint(50000, 500000, 200)
})

# -------------------------------
# FEATURES & TARGET
# -------------------------------

features = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath",
    "Neighborhood"
]

X = data[features]
y = data["SalePrice"]

# -------------------------------
# PREPROCESSING
# -------------------------------

num_features = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath"
]

cat_features = ["Neighborhood"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ]
)

# -------------------------------
# MODEL PIPELINE
# -------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# -------------------------------
# TRAIN MODEL
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# SAVE MODEL
# -------------------------------

joblib.dump(model, "house_price_model.pkl")

print("Model trained and saved successfully.")
