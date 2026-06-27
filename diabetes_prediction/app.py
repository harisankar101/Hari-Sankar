from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("diabetes_model.pkl")


from flask import Flask, request, jsonify, render_template

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    features = np.array([[
        data["Pregnancies"],
        data["Glucose"],
        data["BloodPressure"],
        data["SkinThickness"],
        data["Insulin"],
        data["BMI"],
        data["DiabetesPedigreeFunction"],
        data["Age"]
    ]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Diabetic"
    else:
        result = "Not Diabetic"

    return jsonify({
        "prediction": int(prediction[0]),
        "result": result
    })


if __name__ == "__main__":
    app.run(debug=True)