"""Shared dataset configuration."""

import os
from decimal import Decimal, InvalidOperation


def pems_ratios(train=None, valid=None):
    """Resolve PEMS ratios without rounding decimal split boundaries."""
    try:
        train = Decimal(str(train if train is not None else os.getenv("PEMS_TRAIN_RATIO", "0.7")))
        valid = Decimal(str(valid if valid is not None else os.getenv("PEMS_VALID_RATIO", "0.1")))
    except InvalidOperation as error:
        raise ValueError("PEMS ratios must be decimal numbers") from error
    if not (train.is_finite() and valid.is_finite() and 0 < train and 0 < valid
            and train + valid < 1):
        raise ValueError("PEMS train and validation ratios must leave a positive test ratio")
    return train, valid
