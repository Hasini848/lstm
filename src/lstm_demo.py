import numpy as np


def generate_series(points=120, seasonality=10, noise=1.2):
    time = np.arange(points)
    trend = 0.02 * time
    seasonal = np.sin(2 * np.pi * time / seasonality)
    random_component = np.random.randn(points) * noise
    return trend + seasonal + random_component


def simple_lstm_style_forecast(series, horizon=6, sequence_length=8):
    values = np.asarray(series, dtype=float)
    if len(values) < sequence_length:
        raise ValueError("The series must be longer than the sequence length")

    forecast = []
    for _ in range(horizon):
        window = values[-sequence_length:]
        next_value = float(np.mean(window))
        forecast.append(next_value)
        values = np.append(values, next_value)
    return np.asarray(forecast)
