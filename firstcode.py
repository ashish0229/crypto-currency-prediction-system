import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# Style
plt.style.use('fivethirtyeight')

# Download BTC data from last 15 years
end = datetime.now()
start = datetime(end.year - 15, end.month, end.day)
stock = 'BTC-USD'
stock_data = yf.download(stock, start=start, end=end)

# Check data
if stock_data.empty:
    print("No data downloaded.")
else:
    # Close price
    closing_data = stock_data['Close'].dropna()

    # Moving averages
    stock_data['MA_100'] = closing_data.rolling(window=100).mean()
    stock_data['MA_365'] = closing_data.rolling(window=365).mean()

    # Plot closing price + MAs
    plt.figure(figsize=(15, 6))
    plt.plot(closing_data.index, closing_data, label='Close Price', color='blue')
    plt.plot(stock_data['MA_100'], label='100-Day MA', color='limegreen', linestyle='--')
    plt.plot(stock_data['MA_365'], label='365-Day MA', color='orange', linestyle='--')
    plt.title("BTC-USD: Closing Price with MAs")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Scale data
    closing_df = pd.DataFrame(closing_data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(closing_df)

    # Create sequences
    x_data = []
    y_data = []
    base_days = 100
    for i in range(base_days, len(scaled_data)):
        x_data.append(scaled_data[i - base_days:i])
        y_data.append(scaled_data[i])

    x_data = np.array(x_data)
    y_data = np.array(y_data)

    # Reshape for LSTM
    x_data = x_data.reshape(x_data.shape[0], x_data.shape[1], 1)

    # Train/test split
    train_size = int(len(x_data) * 0.9)
    x_train, y_train = x_data[:train_size], y_data[:train_size]
    x_test, y_test = x_data[train_size:], y_data[train_size:]

    # LSTM model
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(x_train.shape[1], 1)),
        LSTM(64),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()

    # Train
    model.fit(x_train, y_train, batch_size=5, epochs=10)

    # Predict
    predictions = model.predict(x_test)
    inv_predictions = scaler.inverse_transform(predictions)
    inv_y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Plot prediction vs actual
    plt.figure(figsize=(14, 6))
    plt.plot(inv_y_test, label='Actual Price', color='blue')
    plt.plot(inv_predictions, label='Predicted Price', color='red')
    plt.title('BTC Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Forecast next 10 days
    last_100 = scaled_data[-100:].reshape(1, -1, 1)
    future_predictions = []
    for _ in range(10):
        next_day = model.predict(last_100)
        future_predictions.append(scaler.inverse_transform(next_day)[0][0])
        last_100 = np.append(last_100[:, 1:, :], next_day.reshape(1, 1, -1), axis=1)

    # Generate future dates
    last_date = closing_data.index[-1]
    future_dates = [last_date + timedelta(days=i) for i in range(1, 11)]

    # Plot only 10-day future predictions
    plt.figure(figsize=(10, 5))
    plt.plot(future_dates, future_predictions, marker='o', color='red', label='10-Day Future Predictions')
    plt.title("BTC-USD: 10-Day Future Price Prediction")
    plt.xlabel("Future Date")
    plt.ylabel("Predicted Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Accuracy metrics


    mae = mean_absolute_error(inv_y_test, inv_predictions)
    mse = mean_squared_error(inv_y_test, inv_predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(inv_y_test, inv_predictions)

    print(f"📈 BTC Price Prediction Accuracy Metrics:")
    print(f" - MAE : {mae:.2f} USD")  #Measures the average of the absolute errors between predicted and actual prices
    print(f" - MSE : {mse:.2f}")      #Measures the average squared difference between predictions and actual values
    print(f" - RMSE: {rmse:.2f} USD") #Std. dev. of prediction error
    print(f" - R² Score: {r2:.4f}")   #Indicates how well your model explains the variance in the actual prices

