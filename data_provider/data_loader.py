"""Chronological forecasting windows and training-only standardization."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from data_provider import pems_ratios
from utils.timefeatures import time_features


class _ForecastDataset(Dataset):
    def __init__(self, size, flag, scale):
        self.seq_len, self.label_len, self.pred_len = size
        self.split = ("train", "val", "test").index(flag)
        self.scale = scale
        self.scaler = StandardScaler()
        self.target_index = None

    def _prepare(self, values, bounds, carry_context, fill_missing=False):
        train_end = bounds[1]
        start = bounds[self.split]
        if self.split and carry_context:
            start = max(0, start - self.seq_len)
        end = bounds[self.split + 1]
        if end - start < self.seq_len + self.pred_len:
            split = ("train", "val", "test")[self.split]
            raise ValueError(
                f"The {split} split has {end - start} available rows but each window "
                f"requires {self.seq_len + self.pred_len}"
            )
        split_values = values[start:end]
        if self.scale:
            self.scaler.fit(values[:train_end])
            split_values = self.scaler.transform(split_values)
        if fill_missing:
            split_values = pd.DataFrame(split_values).ffill().bfill().to_numpy()
        self.data_x = self.data_y = split_values
        return start, end

    def __getitem__(self, index):
        x_end = index + self.seq_len
        y_start = x_end - self.label_len
        y_end = x_end + self.pred_len
        return (
            self.data_x[index:x_end],
            self.data_y[y_start:y_end],
            self.data_stamp[index:x_end],
            self.data_stamp[y_start:y_end],
        )

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, values):
        shape = values.shape
        return self.scaler.inverse_transform(values.reshape(-1, shape[-1])).reshape(shape)


class Dataset_Custom(_ForecastDataset):
    """Dated CSV with chronological 70/10/20 splits and historical context."""

    def __init__(self, root_path, flag="train", size=None, features="S",
                 data_path="ETTh1.csv", target="OT", scale=True, timeenc=0, freq="h"):
        super().__init__(size or (96, 48, 96), flag, scale)
        path = Path(root_path) / data_path
        frame = pd.read_csv(path)
        if "date" not in frame:
            raise ValueError(f"{path} must have a 'date' column")
        if features in {"S", "MS"} and target not in frame:
            raise ValueError(f"Target column {target!r} is missing from {path}")

        columns = [column for column in frame if column not in {"date", target}]
        if target in frame:
            columns.append(target)
        if features == "S":
            columns = [target]
        if not columns:
            raise ValueError(f"{path} must have at least one numeric data column")
        if features == "MS":
            self.target_index = columns.index(target)

        bounds = self._split_bounds(len(frame))
        start, end = self._prepare(frame[columns].to_numpy(), bounds, carry_context=True)
        dates = pd.DatetimeIndex(pd.to_datetime(frame["date"].iloc[start:end]))
        if timeenc == 1:
            self.data_stamp = time_features(dates, freq=freq).T
        else:
            features = [dates.month, dates.day, dates.dayofweek, dates.hour]
            if self.steps_per_hour > 1:
                features.append(dates.minute // 15)
            self.data_stamp = np.column_stack(features)

    steps_per_hour = 1

    def _split_bounds(self, rows):
        return 0, rows * 70 // 100, rows - rows * 20 // 100, rows


class Dataset_ETT_hour(Dataset_Custom):
    """Hourly ETT benchmark using its fixed 12/4/4 month convention."""

    def _split_bounds(self, rows):
        month = 30 * 24 * self.steps_per_hour
        if rows < 20 * month:
            raise ValueError(f"Expected at least {20 * month} rows in the ETT benchmark")
        return 0, 12 * month, 16 * month, 20 * month


class Dataset_ETT_minute(Dataset_ETT_hour):
    """Quarter-hourly ETT benchmark using the same fixed months."""

    steps_per_hour = 4


class Dataset_PEMS(_ForecastDataset):
    """PEMS NPZ with input and target windows contained within each split."""

    def __init__(self, root_path, flag="train", size=None, features="M",
                 data_path="PEMS08.npz", target="OT", scale=True, timeenc=0, freq="h",
                 train_ratio=None, valid_ratio=None):
        super().__init__(size or (96, 48, 12), flag, scale)
        if features != "M":
            raise ValueError("PEMS supports multivariate forecasting (--features M)")
        with np.load(Path(root_path) / data_path, allow_pickle=False) as archive:
            data = archive["data"]
        if data.ndim == 3:
            data = data[:, :, 0]
        if data.ndim != 2:
            raise ValueError(f"Expected PEMS data with axes [time, variables], got {data.shape}")

        train, valid = pems_ratios(train_ratio, valid_ratio)
        rows = len(data)
        bounds = 0, int(train * rows), int((train + valid) * rows), rows
        self._prepare(data, bounds, carry_context=False, fill_missing=True)
        self.data_stamp = np.empty((len(self.data_x), 0), dtype=np.float32)
