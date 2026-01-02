import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


# Function to download stock data
def download_stock_data(symbol, start_date, end_date):
    stock_data = yf.download(symbol, start=start_date, end=end_date)
    return stock_data


# Function to create features from stock data
def create_features(data):
    data['Date'] = pd.to_datetime(data.index)  # Convert index to datetime
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Day'] = data['Date'].dt.day
    data['Weekday'] = data['Date'].dt.weekday
    return data


# Function to split data into training and testing sets
def split_data(data):
    features = ['Year', 'Month', 'Day', 'Weekday']
    X = data[features]
    y = data['Close']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test


# Function to train the machine learning model
def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


# Function to evaluate the model
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    return mse, predictions


# Function to plot actual vs predicted prices
def plot_predictions(y_test, predictions, title):
    plt.figure(figsize=(10, 6))
    plt.plot(y_test.index, y_test.values, label='Actual Price', color='blue')
    plt.plot(y_test.index, predictions, label='Predicted Price', color='red')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Stock Price')
    plt.legend()
    st.pyplot(plt)


# Function to visualize stock data (open, high, low, close, volume)
def visualize_stock_data(data):
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    # Plotting volumes
    axes[0, 0].plot(data.index, data['Volume'], label='Volume', color='purple')
    axes[0, 0].set_title('Stock Volume')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Volume')
    axes[0, 0].legend()

    # Plotting open prices
    axes[0, 1].plot(data.index, data['Open'], label='Open Price', color='green')
    axes[0, 1].set_title('Stock Open Price')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Price')
    axes[0, 1].legend()

    # Plotting high prices
    axes[1, 0].plot(data.index, data['High'], label='High Price', color='orange')
    axes[1, 0].set_title('Stock High Price')
    axes[1, 0].set_xlabel('Date')
    axes[1, 0].set_ylabel('Price')
    axes[1, 0].legend()

    # Plotting low prices
    axes[1, 1].plot(data.index, data['Low'], label='Low Price', color='red')
    axes[1, 1].set_title('Stock Low Price')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Price')
    axes[1, 1].legend()

    # Plotting close prices
    axes[2, 0].plot(data.index, data['Close'], label='Close Price', color='blue')
    axes[2, 0].set_title('Stock Close Price')
    axes[2, 0].set_xlabel('Date')
    axes[2, 0].set_ylabel('Price')
    axes[2, 0].legend()

    plt.tight_layout()
    st.pyplot(fig)


# Function to visualize training data (Open, Close, High, Low)
def visualize_training_data(data):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plotting Open price during training
    axes[0, 0].plot(data.index, data['Open'], label='Open Price', color='green')
    axes[0, 0].set_title('Training Data: Open Price')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Price')
    axes[0, 0].legend()

    # Plotting Close price during training
    axes[0, 1].plot(data.index, data['Close'], label='Close Price', color='blue')
    axes[0, 1].set_title('Training Data: Close Price')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Price')
    axes[0, 1].legend()

    # Plotting High price during training
    axes[1, 0].plot(data.index, data['High'], label='High Price', color='orange')
    axes[1, 0].set_title('Training Data: High Price')
    axes[1, 0].set_xlabel('Date')
    axes[1, 0].set_ylabel('Price')
    axes[1, 0].legend()

    # Plotting Low price during training
    axes[1, 1].plot(data.index, data['Low'], label='Low Price', color='red')
    axes[1, 1].set_title('Training Data: Low Price')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Price')
    axes[1, 1].legend()

    plt.tight_layout()
    st.pyplot(fig)


# Function to get future price predictions
def get_future_predictions(model, last_data_point, num_days):
    future_dates = pd.date_range(start=last_data_point, periods=num_days + 1, freq='B')[1:]
    future_features = pd.DataFrame(index=future_dates)
    future_features['Year'] = future_features.index.year
    future_features['Month'] = future_features.index.month
    future_features['Day'] = future_features.index.day
    future_features['Weekday'] = future_features.index.weekday
    future_predictions = model.predict(future_features)
    return future_dates, future_predictions


# Function to save stock data to CSV
def save_data_to_csv(data, file_path):
    data.to_csv(file_path)
    st.write(f"Data saved to {file_path}")


# Streamlit interface for user inputs and interactions
def main():
    st.title('Stock Price Prediction')

    # User input for stock symbol, start date, end date, and prediction duration
    symbol = st.text_input("Enter the stock symbol:", "AAPL")
    start_date = st.date_input("Start Date", pd.to_datetime("2020-01-01"))
    end_date = st.date_input("End Date", pd.to_datetime("2023-01-01"))
    num_days = st.number_input("Number of days for future price prediction:", min_value=1, max_value=30, value=5)

    # Download stock data
    if st.button('Get Stock Data'):
        stock_data = download_stock_data(symbol, start_date, end_date)
        stock_data = create_features(stock_data)

        # Save stock data to CSV
        save_data_to_csv(stock_data, "D:/pavan/sp.csv")  # Saving to the specified path

        # Display current price
        current_price = stock_data['Close'].iloc[-1]
        st.write(f"Current Price of {symbol}: {current_price}")

        # Visualize stock data
        visualize_stock_data(stock_data)

        # Visualize training data
        visualize_training_data(stock_data)

        # Split data
        X_train, X_test, y_train, y_test = split_data(stock_data)

        # Train model
        model = train_model(X_train, y_train)

        # Evaluate model
        mse, predictions = evaluate_model(model, X_test, y_test)
        st.write(f"Mean Squared Error: {mse}")

        # Plot actual vs predicted prices for last 10 days
        plot_predictions(y_test[-10:], predictions[-10:], title=f'Last 10 Days: Actual vs Predicted Prices for {symbol}')

        # Get future price predictions
        last_data_point = stock_data.index[-1]
        future_dates, future_predictions = get_future_predictions(model, last_data_point, num_days)

        # Display future price predictions
        st.write("Future Price Predictions:")
        for date, prediction in zip(future_dates, future_predictions):
            st.write(f'{date.date()}: {prediction}')


if __name__ == "__main__":
    main()
