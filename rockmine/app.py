from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)
model = joblib.load('rock_mine_model.pkl')

@app.route('/')
def home():
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input from form
        features = [float(x) for x in request.form.values()]
        data = np.array([features])
        prediction = model.predict(data)[0]
        result = 'Mine' if prediction == 1 else 'Rock'
        return render_template('form.html', prediction_text=f"Prediction: {result}")
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
