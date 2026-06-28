from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Latest sample data for Delhi NCR (max temperatures, July 24–30, 2025)
dates = np.array([
    '2025-07-24', '2025-07-25', '2025-07-26',
    '2025-07-27', '2025-07-28', '2025-07-29', '2025-07-30'
])
dates = np.array([datetime.strptime(date, "%Y-%m-%d") for date in dates])
temperatures = np.array([32.2, 36.0, 36.8, 37.0, 35.8, 36.3, 31.7])

# Prepare data for regression
days_since = np.array([(date - dates[0]).days for date in dates]).reshape(-1, 1)
model = LinearRegression()
model.fit(days_since, temperatures)

# Prediction for the next 5 days from today (2025-07-31)
today = datetime(2025, 7, 31) 
days_to_predict = 5
future_dates = [today + timedelta(days=i) for i in range(days_to_predict)]
future_days_since = np.array([(date - dates[0]).days for date in future_dates]).reshape(-1, 1)
future_temperatures = model.predict(future_days_since)

for i, date in enumerate(future_dates):
    print(f"Predicted temperature on {date.strftime('%Y-%m-%d')}: {future_temperatures[i]:.2f} °C")

# Plotting
plt.figure(figsize=(10, 6))
plt.scatter(dates, temperatures, color='blue', label='Actual max temperatures')
plt.plot(dates, model.predict(days_since), color='red', linestyle='-', linewidth=2, label='Linear regression')
plt.scatter(future_dates, future_temperatures, color='green', label='Predicted temperatures')
plt.title('Delhi NCR: Max Temperature Prediction')
plt.xlabel('Date')
plt.ylabel('Max Temperature (°C)')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()