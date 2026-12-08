"""Streaming pointwise forecasting metrics."""

import numpy as np


class ForecastMetrics:
    def __init__(self):
        self.count = 0
        self.absolute_error = 0.0
        self.squared_error = 0.0

    def update(self, prediction, target):
        error = np.subtract(prediction, target, dtype=np.float64)
        self.count += error.size
        self.absolute_error += float(np.abs(error).sum())
        self.squared_error += float(np.square(error).sum())

    def compute(self):
        mse = self.squared_error / self.count
        return {"mse": mse, "mae": self.absolute_error / self.count, "rmse": mse**0.5}
