import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data():

    df = pd.read_csv("../data/flight_delay_timeseries.csv")

    features = df.drop("delay_minutes", axis=1)
    target = df["delay_minutes"]

    scaler = MinMaxScaler()

    scaled_features = scaler.fit_transform(features)

    return scaled_features, target.values, scaler


def create_sequences(features, target, sequence_length=20):

    X = []
    y = []

    for i in range(sequence_length, len(features)):
        X.append(features[i-sequence_length:i])
        y.append(target[i])

    return np.array(X), np.array(y)