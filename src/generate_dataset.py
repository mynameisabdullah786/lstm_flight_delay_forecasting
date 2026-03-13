import pandas as pd
import numpy as np

np.random.seed(42)

rows = 5000

data = {
    "weather_severity": np.random.randint(0,10,rows),
    "runway_traffic": np.random.randint(20,80,rows),
    "airport_congestion": np.random.randint(0,10,rows),
    "turnaround_time": np.random.randint(30,120,rows)
}

df = pd.DataFrame(data)

df["delay_minutes"] = (
    df["weather_severity"]*3 +
    df["runway_traffic"]*0.4 +
    df["airport_congestion"]*2 +
    df["turnaround_time"]*0.2 +
    np.random.normal(0,5,rows)
)

df.to_csv("../data/flight_delay_timeseries.csv", index=False)

print("Time-series dataset created")