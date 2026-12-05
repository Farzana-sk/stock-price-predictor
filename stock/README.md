# Multi-Market Stock Price Predictor

Estimates the next trading day's closing price for US and Indian stocks.

## My Contributions
- Added Random Forest and compared it with Linear Regression
- Added MAE, RMSE and R² evaluation, with automatic model selection
- Displayed the model comparison in the UI
- Added ₹ / $ currency support
- Showed the prediction as a separate next-day point on the chart
- Updated dependencies for Python 3.12

## Tech Stack
Python, Flask, scikit-learn, pandas, NumPy, yfinance, Chart.js, HTML, CSS, JavaScript

## Run Locally
1. `cd stock/backend`
2. `pip install -r requirements.txt`
3. `python app.py`
4. In a second terminal: `cd stock/frontend`, then `python -m http.server 8000`
5. Open http://localhost:8000

## Note
For educational purposes only. Not financial advice.

## Credits
Base project: https://github.com/mohammadalisk5859/stock-closing-value-predector-