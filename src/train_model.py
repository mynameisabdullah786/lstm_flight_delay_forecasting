import joblib
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from preprocess import load_data, create_sequences

features, target, scaler = load_data()

X, y = create_sequences(features, target)

model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2))

model.add(LSTM(64))
model.add(Dropout(0.2))

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

model.fit(
    X,
    y,
    epochs=15,
    batch_size=32,
    validation_split=0.2
)

model.save("../models/lstm_delay_model.h5")

joblib.dump(scaler, "../models/scaler.pkl")

print("LSTM model trained and saved")