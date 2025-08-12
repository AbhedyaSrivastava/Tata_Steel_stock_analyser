import pandas as pd
import joblib
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt


def predict_and_evaluate(new_data_filepath):
    """
    Loads a pre-trained model, makes predictions on new data,
    evaluates the performance, and plots the results.
    Args:
        new_data_filepath (str): The path to the new CSV data file.

    Returns:
        numpy.ndarray: The predictions.
    """
    model = joblib.load('stock_predictor_model.joblib')


    new_df = pd.read_csv(new_data_filepath)
    
    original_df = new_df.copy()

    if original_df.isnull().sum().sum() > 0:
        print("Warning: New data contains missing values. Rows with missing values will be dropped before prediction.")
        original_df.dropna(inplace=True)

    true_values = original_df['Close Price']

    predict_df = original_df.drop(columns=['Close Price'])

    print(f"Making predictions on {len(predict_df)} new data points...")
    predictions = model.predict(predict_df)

    r2 = r2_score(true_values, predictions)
    mae = mean_absolute_error(true_values, predictions)
    rmse = np.sqrt(mean_squared_error(true_values, predictions))

    print("\n--- Prediction Performance ---")
    print(f"R-squared (R²): {r2:.3f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print("--------------------------\n")


    plt.figure(figsize=(15, 7))
    plt.plot(original_df.index, original_df['Close Price'], label='Actual Price', color='blue', marker='.')
    plt.plot(original_df.index, original_df['Predicted Close Price'], label='Predicted Price', color='red', linestyle='--')
    plt.title('Stock Price: Actual vs. Predicted')
    plt.xlabel('Data Point Index')
    plt.ylabel('Close Price')
    plt.legend()
    plt.grid(True)
    plt.show()

    return original_df


if __name__ == '__main__':
    results_df = predict_and_evaluate('/Volumes/Abhi1TB/Stock analyser/500470.csv')
    print("\nGenerated Predictions (with actuals for comparison):")
    print(results_df[['Close Price', 'Predicted Close Price']].head())
