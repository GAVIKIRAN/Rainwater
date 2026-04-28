import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor

# Load data
data = pd.read_csv("rainfall_data.csv")

X = data[['Day']]
y = data['Rainfall']

# Advanced model
model = RandomForestRegressor(n_estimators=100)
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("✅ Model trained and saved!")