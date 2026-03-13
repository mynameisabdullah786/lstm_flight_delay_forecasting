from flask import Flask, request, jsonify
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("../models/lstm_delay_model.h5")
scaler = joblib.load("../models/scaler.pkl")

sequence_length = 20

@app.route("/predict_delay", methods=["POST"])
def predict():

    data = request.json["sequence"]

    data = np.array(data)

    scaled = scaler.transform(data)

    X = scaled.reshape(1, sequence_length, scaled.shape[1])

    prediction = model.predict(X)

    return jsonify({
        "predicted_delay_minutes": float(prediction[0][0])
    })


if __name__ == "__main__":
    app.run(debug=True)