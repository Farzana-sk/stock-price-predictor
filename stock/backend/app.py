import os
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import yfinance as yf
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)
@app.route("/")
def home():
    return send_from_directory(
        os.path.join(app.root_path, "..", "frontend"), "index.html"
    )

# 1. Fetch historical stock data
def fetch_stock_data(symbol, days=60):
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

        data = yf.download(
            symbol,
            start=start_date,
            end=end_date,
            progress=False
        )

        if data is None or data.empty:
            return None

        # Handle different Yahoo Finance column formats
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        return data

    except Exception as e:
        print("Data fetching error:", e)
        return None


# 2. Prepare data for Machine Learning
def prepare_data(prices, window=5):
    X = []
    y = []

    for i in range(window, len(prices)):
        X.append(prices[i-window:i])
        y.append(prices[i])

    return np.array(X), np.array(y)


# 3. Compare Machine Learning models
def compare_models(X, y):

    split = int(len(X) * 0.8)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        results[name] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2)
        }

    # Select model with lowest MAE
    best_model_name = min(
        results,
        key=lambda name: results[name]["MAE"]
    )

    return best_model_name, results


# 4. Predict next closing price
def predict_price(symbol, days=60):

    try:
        data = fetch_stock_data(symbol, days)

        if data is None or len(data) < 20:
            return None

        close_prices = data["Close"]

        if isinstance(close_prices, pd.DataFrame):
            close_prices = close_prices.iloc[:, 0]

        prices = close_prices.dropna().values.astype(float)

        if len(prices) < 20:
            return None

        # Prepare training data
        X, y = prepare_data(prices)

        if len(X) < 10:
            return None

        # Compare both models
        best_model_name, results = compare_models(X, y)

        # Select the best model
        if best_model_name == "Linear Regression":
            final_model = LinearRegression()
        else:
            final_model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

        # Train selected model using all available data
        final_model.fit(X, y)

        # Predict next trading day's closing price
        last_prices = prices[-5:].reshape(1, -1)

        predicted_price = float(
            final_model.predict(last_prices)[0]
        )

        current_price = float(prices[-1])

        change = predicted_price - current_price

        change_percent = (
            (change / current_price) * 100
        )

        return {
            "current_price": current_price,
            "predicted_price": predicted_price,
            "change": float(change),
            "change_percent": float(change_percent),
            "selected_model": best_model_name,
            "model_comparison": results,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        print("Prediction error:", e)
        return None


# 5. Get historical data for charts
def get_historical_data(symbol, days=60):

    try:
        data = fetch_stock_data(symbol, days)

        if data is None:
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.copy()

        data["Date"] = data.index.strftime("%Y-%m-%d")

        result = data[
            ["Date", "Close", "Open", "High", "Low", "Volume"]
        ].tail(days)

        return result.astype(
            {"Close": float, "Open": float,
             "High": float, "Low": float, "Volume": float}
        ).to_dict("records")

    except Exception as e:
        print("Historical data error:", e)
        return None


# 6. Prediction API
@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json() or {}

        symbol = data.get("symbol", "").strip().upper()
        days = int(data.get("days", 60))

        if not symbol:
            return jsonify({"error": "Symbol is required"}), 400

        if not 20 <= days <= 365:
            return jsonify({
                "error": "Days must be between 20 and 365"
            }), 400

        prediction = predict_price(symbol, days)

        if prediction is None:
            return jsonify({
                "error": "Could not predict price. Check symbol or data."
            }), 404

        return jsonify(prediction), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# 7. Historical data API
@app.route("/api/historical", methods=["POST"])
def historical():

    try:
        data = request.get_json() or {}

        symbol = data.get("symbol", "").strip().upper()
        days = int(data.get("days", 60))

        if not symbol:
            return jsonify({"error": "Symbol is required"}), 400

        if not 20 <= days <= 365:
            return jsonify({"error": "Invalid number of days"}), 400

        hist_data = get_historical_data(symbol, days)

        if hist_data is None:
            return jsonify({"error": "Historical data unavailable"}), 404

        return jsonify({"data": hist_data}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# 8. Stock search API
@app.route("/api/search", methods=["GET"])
def search():

    try:
        query = request.args.get("q", "").strip().upper()

        if not query:
            return jsonify({"results": []}), 200

        data = yf.download(
            query,
            period="5d",
            progress=False
        )

        if data is not None and not data.empty:

            ticker = yf.Ticker(query)

            return jsonify({
                "results": [{
                    "symbol": query,
                    "name": ticker.info.get("longName", query)
                }]
            }), 200

        return jsonify({"results": []}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# 9. Backend health check
@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "message": "Stock Predictor Backend is running"
    }), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)
