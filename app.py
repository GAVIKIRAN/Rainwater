from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    day = int(request.form['day'])
    area = float(request.form['area'])
    capacity = float(request.form['capacity'])

    efficiency = 0.8

    # Predict next 7 days rainfall
    days = np.array(range(day, day+7)).reshape(-1, 1)
    predictions = model.predict(days)

    total_rainfall = sum(predictions)

    # Water calculation
    water_collected = total_rainfall * area * efficiency

    # Tank calculation (cumulative)
    tank_percentage = min((water_collected / capacity) * 100, 100)

    # Smart alerts
    if tank_percentage >= 100:
        alert = "🚨 Overflow expected! Plan water release."
    elif tank_percentage > 75:
        alert = "⚠️ Tank nearing full capacity."
    elif tank_percentage < 30:
        alert = "💧 Low storage. Conserve water."
    else:
        alert = "✅ Optimal water level."

    return render_template("index.html",
                           prediction=round(total_rainfall, 2),
                           water=round(water_collected, 2),
                           tank=round(tank_percentage, 2),
                           alert=alert,
                           chart_data=list(map(float, predictions)))

if __name__ == "__main__":
    app.run(debug=True)