"""Build data loaders and apply the two channel diagnostics."""

import numpy as np
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_PEMS


DATASETS = {
    "custom": Dataset_Custom,
    "ETTh1": Dataset_ETT_hour,
    "ETTh2": Dataset_ETT_hour,
    "ETTm1": Dataset_ETT_minute,
    "ETTm2": Dataset_ETT_minute,
    "PEMS": Dataset_PEMS,
}


def _select_channels(dataset, indices):
    if dataset.target_index is not None:
        target_position = np.flatnonzero(indices == dataset.target_index)
        if not target_position.size:
            raise ValueError("The selected channels exclude the target variable")
        dataset.target_index = int(target_position[0])
    dataset.data_x = dataset.data_x[:, indices]
    dataset.data_y = dataset.data_x
    if dataset.scale:
        scaler = dataset.scaler
        scaler.mean_ = scaler.mean_[indices]
        scaler.scale_ = scaler.scale_[indices]
        scaler.var_ = scaler.var_[indices]
        scaler.n_features_in_ = len(indices)


def _channel_order(width, mode, seed, block_size):
    if mode == "original":
        return None
    if mode == "reverse":
        return np.arange(width - 1, -1, -1)
    rng = np.random.default_rng(seed)
    if mode == "random":
        return rng.permutation(width)
    if mode in {"block", "block_shuffle"}:
        blocks = [
            np.arange(start, min(start + block_size, width))
            for start in range(0, width, block_size)
        ]
        rng.shuffle(blocks)
        return np.concatenate(blocks)
    raise ValueError(f"Unsupported channel order {mode!r}")


def _apply_shift(dataset, flag, args):
    splits = set(args.perturb_split.replace(",", " ").split())
    if "none" in splits or ("all" not in splits and flag not in splits):
        return

    maximum = args.global_time_shift_max or args.channel_time_shift_max
    if not maximum:
        return

    offsets = {"train": 0, "val": 10000, "test": 20000}
    rng = np.random.default_rng(args.input_perturb_seed + offsets[flag])
    data = dataset.data_x
    if args.global_time_shift_max:
        shifted = np.roll(data, int(rng.integers(1, maximum + 1)), axis=0)
    else:
        shifts = rng.integers(1, maximum + 1, size=data.shape[1])
        shifted = np.empty_like(data)
        for channel, shift in enumerate(shifts):
            shifted[:, channel] = np.roll(data[:, channel], shift)

    # Shift inputs and targets together. Calendar marks stay on the original grid.
    dataset.data_x = dataset.data_y = shifted


def data_provider(args, flag):
    dataset_class = DATASETS[args.data]
    split_overrides = {}
    if dataset_class is Dataset_PEMS:
        split_overrides = dict(train_ratio=args.pems_train_ratio, valid_ratio=args.pems_valid_ratio)
    dataset = dataset_class(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=(args.seq_len, args.label_len, args.pred_len),
        features=args.features,
        target=args.target,
        timeenc=int(args.embed == "timeF"),
        freq=args.freq,
        **split_overrides,
    )
    width = dataset.data_x.shape[-1]
    if args.partial_channels > 0:
        start = args.partial_start_index
        end = start + args.partial_channels
        if end > width:
            raise ValueError(f"Channel range [{start}, {end}) exceeds dataset width {width}")
        _select_channels(dataset, np.arange(start, end))
        width = args.partial_channels
    if width != args.enc_in:
        raise ValueError(f"Expected --enc_in {width} for {args.data_path}, got {args.enc_in}")

    order = _channel_order(width, args.channel_order, args.channel_order_seed, args.channel_block_size)
    if order is not None:
        _select_channels(dataset, order)
    _apply_shift(dataset, flag, args)

    return dataset, DataLoader(
        dataset, batch_size=args.batch_size, shuffle=flag == "train", num_workers=args.num_workers
    )
