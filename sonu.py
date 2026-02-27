
# ============================================
# SALES FORECASTING MODEL - COMPLETE PROJECT
# ============================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================
# STEP 1: LOAD DATASET
# ============================================

# Replace with your dataset file
# Example CSV format:
# Date,Sales,Price,Promotion

try:
    df = pd.read_csv(r"C:\Users\sonus\OneDrive\Documents\sales.csv")
    print("Dataset loaded successfully")
except:
    print("sales.csv not found, creating sample dataset...")
    
    # Create sample dataset
    dates = pd.date_range(start="2023-01-01", periods=365)
    sales = np.random.randint(100, 500, size=365)
    price = np.random.randint(50, 100, size=365)
    promotion = np.random.randint(0, 2, size=365)

    df = pd.DataFrame({
        "Date": dates,
        "Sales": sales,
        "Price": price,
        "Promotion": promotion
    })


# ============================================
# STEP 2: DATA PREPROCESSING
# ============================================

print("\nPreprocessing data...")

# Convert date column
df['Date'] = pd.to_datetime(df['Date'])

# Create new features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Weekday'] = df['Date'].dt.weekday

# Check missing values
df.fillna(method='ffill', inplace=True)

print("Data preprocessing completed")


# ============================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ============================================

print("\nShowing sales trend graph...")

plt.figure(figsize=(10,5))
plt.plot(df['Date'], df['Sales'])
plt.title("Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()


# ============================================
# STEP 4: FEATURE SELECTION
# ============================================

features = ['Year', 'Month', 'Day', 'Weekday', 'Price', 'Promotion']
X = df[features]
y = df['Sales']


# ============================================
# STEP 5: TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

print("\nTrain size:", len(X_train))
print("Test size:", len(X_test))


# ============================================
# STEP 6: TRAIN MODELS
# ============================================

print("\nTraining models...")

# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100)
rf_model.fit(X_train, y_train)

print("Models trained successfully")


# ============================================
# STEP 7: PREDICTIONS
# ============================================

lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)


# ============================================
# STEP 8: MODEL EVALUATION FUNCTION
# ============================================

def evaluate_model(name, y_test, y_pred):

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n{name} Performance:")
    print("MAE :", mae)
    print("RMSE:", rmse)
    print("R2  :", r2)

    return rmse


# Evaluate both models
lr_rmse = evaluate_model("Linear Regression", y_test, lr_pred)
rf_rmse = evaluate_model("Random Forest", y_test, rf_pred)


# ============================================
# STEP 9: SELECT BEST MODEL
# ============================================

if rf_rmse < lr_rmse:
    best_model = rf_model
    print("\nBest Model: Random Forest")
else:
    best_model = lr_model
    print("\nBest Model: Linear Regression")


# ============================================
# STEP 10: FUTURE SALES FORECAST (NEXT 30 DAYS)
# ============================================

print("\nForecasting next 30 days...")

future_dates = pd.date_range(start=df['Date'].max(), periods=30)

future_df = pd.DataFrame()
future_df['Date'] = future_dates

future_df['Year'] = future_df['Date'].dt.year
future_df['Month'] = future_df['Date'].dt.month
future_df['Day'] = future_df['Date'].dt.day
future_df['Weekday'] = future_df['Date'].dt.weekday

# Assume average price and promotion
future_df['Price'] = df['Price'].mean()
future_df['Promotion'] = 0

future_X = future_df[features]

future_predictions = best_model.predict(future_X)


# ============================================
# STEP 11: SHOW FORECAST RESULTS
# ============================================

future_df['Predicted Sales'] = future_predictions

print("\nFuture Sales Forecast:")
print(future_df[['Date', 'Predicted Sales']])


# ============================================
# STEP 12: VISUALIZATION
# ============================================

plt.figure(figsize=(10,5))

plt.plot(df['Date'], df['Sales'], label="Actual Sales")

plt.plot(future_df['Date'],
         future_df['Predicted Sales'],
         label="Forecast Sales")

plt.title("Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

plt.show()


# ============================================
# END OF PROJECT
# ============================================

print("\nSales Forecasting Completed Successfully!")
