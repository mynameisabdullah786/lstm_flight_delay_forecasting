import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error
from preprocess import load_data, create_sequences

features, target, scaler = load_data()

X, y = create_sequences(features, target)

model = load_model("../models/lstm_delay_model.h5")

pred = model.predict(X)

mae = mean_absolute_error(y, pred)

print("Mean Absolute Error:", mae)