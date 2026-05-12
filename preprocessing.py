import os
import re

import numpy as np
import pandas as pd


def import_data(data_path: str, type: str = "min") -> dict:
    """Load BTC close-price series matching `type` in their filename.

    Returns a dict keyed by the four-digit year found in each filename, mapped
    to a 1-D numpy array of close prices in chronological order.
    """
    raw_data = {}

    for file_name in os.listdir(data_path):
        if type not in file_name:
            continue

        path = os.path.join(data_path, file_name)
        df = pd.read_csv(path)

        close_col = "Close" if "Close" in df.columns else "close"
        ts_col = "Timestamp" if "Timestamp" in df.columns else (
            "timestamp" if "timestamp" in df.columns else None
        )

        if ts_col is not None:
            df[ts_col] = pd.to_datetime(df[ts_col])
            df = df.sort_values(ts_col).reset_index(drop=True)

        year_match = re.search(r"\d{4}", file_name)
        if year_match:
            raw_data[year_match.group(0)] = df[close_col].to_numpy()

    return raw_data


def load_hourly(data_path: str = "data",
                filename: str = "BTC-2017-2024Hourly.csv",
                split_date: str = "2020-01-01"):
    """Load the hourly BTC dataset and return (train, test, timestamps).

    Train is everything before `split_date`; test is from `split_date` onwards.
    Timestamps is the full pandas DatetimeIndex aligned with train+test.
    """
    df = pd.read_csv(os.path.join(data_path, filename))
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    prices = df["Close"].to_numpy(dtype=float)
    timestamps = df["Timestamp"]

    split_idx = int((timestamps < split_date).sum())
    train = prices[:split_idx]
    test = prices[split_idx:]
    return train, test, timestamps
