from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("stacking_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        data = {
            'age': int(request.form['age']),
            'sex': int(request.form['sex']),
            'chest_pain_type': int(request.form['chest_pain_type']),
            'resting_blood_pressure': int(request.form['resting_blood_pressure']),
            'cholesterol_level': int(request.form['cholesterol_level']),
            'fasting_blood_sugar': int(request.form['fasting_blood_sugar']),
            'ECG': int(request.form['ECG']),
            'maximum_heart_rate': int(request.form['maximum_heart_rate']),
            'exercise_induced_angina': int(request.form['exercise_induced_angina']),
            'ST_depression_value': float(request.form['ST_depression_value'])
        }

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Prediction
        prediction = model.predict(df)[0]

        result = "YES ❤️ Disease Present" if prediction == 1 else "NO 💚 Healthy"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)