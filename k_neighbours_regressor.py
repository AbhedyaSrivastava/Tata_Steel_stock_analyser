import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score


# To read from an Excel file, use pd.read_excel() instead of pd.read_csv()
df = pd.read_csv("/Volumes/Abhi1TB/Stock analyser/500470.csv")

# Remove rows with any missing values to prevent errors during scaling/training
initial_rows = len(df)
df.dropna(inplace=True)
print(f"Removed {initial_rows - len(df)} rows with missing values.")
X = df.drop(columns=["Close Price"])
y = df["Close Price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, shuffle  = False, random_state=42)
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsRegressor())
])
param_grid = {'knn__n_neighbors': np.arange(1, 21)}
              
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)             

# Save the best model found by GridSearchCV to a file
joblib.dump(grid_search, 'stock_predictor_model.joblib')
print("Model saved to stock_predictor_model.joblib")

print(f"Best parameters found: {grid_search.best_params_}")
y_pred = grid_search.predict(X_test)
print(f"Test set R^2: {r2_score(y_test, y_pred):.2f}")
print(f"Test set Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
