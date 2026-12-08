"""Train or evaluate FCR-Mamba from a single command."""

import argparse
import json
import random
import re

from data_provider import pems_ratios


DEFAULT_MODEL = "FCR_Mamba"
MODEL_NAMES = {DEFAULT_MODEL: DEFAULT_MODEL, "TimesMamba": DEFAULT_MODEL}
DATASETS = ("custom", "ETTh1", "ETTh2", "ETTm1", "ETTm2", "PEMS")


def boolean(value):
    value = value.lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--model_id", default="forecast", help="run label for checkpoints and metrics")
    parser.add_argument("--is_training", type=int, choices=(0, 1), default=1)
    parser.add_argument("--dry-run", action="store_true", help="print the validated configuration")
    parser.add_argument("--checkpoints", default="./checkpoints/")
    parser.add_argument("--results_dir", default="./results/")

    data = parser.add_argument_group("data")
    data.add_argument("--data", choices=DATASETS, default="custom")
    data.add_argument("--root_path", default="./dataset/electricity/")
    data.add_argument("--data_path", default="electricity.csv")
    data.add_argument("--features", choices=("M", "S", "MS"), default="M")
    data.add_argument("--target", default="OT", help="target column for S and MS")
    data.add_argument("--freq", default="h")
    data.add_argument("--embed", choices=("timeF", "fixed", "learned"), default="timeF")
    data.add_argument("--seq_len", type=int, default=96)
    data.add_argument("--label_len", type=int, default=48)
    data.add_argument("--pred_len", type=int, default=96)
    data.add_argument("--enc_in", type=int, default=321, help="number of input variables")
    data.add_argument("--pems_train_ratio", help="PEMS training fraction (default 0.7)")
    data.add_argument("--pems_valid_ratio", help="PEMS validation fraction (default 0.1)")
    data.add_argument("--inverse", action="store_true", help="report test metrics in original units")

    model = parser.add_argument_group("model")
    model.add_argument("--no_norm", dest="use_norm", action="store_false")
    model.add_argument("--revin_affine", action="store_true")
    model.add_argument("--use_mark", action="store_true")
    model.add_argument("--mark_drop_prob", type=float, default=0.0)
    model.add_argument("--d_model", type=int, default=512)
    model.add_argument("--ssm_expand", type=int, default=1)
    model.add_argument("--e_layers", type=int, default=2)
    model.add_argument("--r_ff", type=int, default=4)
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument("--use_refinement", type=boolean, default=True)
    model.add_argument("--refine_layers", type=int, default=2)
    model.add_argument("--refine_heads", type=int, default=4)
    model.add_argument(
        "--refine_layer_fusion", choices=("learned", "uniform", "last", "first_last"),
        default="learned",
    )
    model.add_argument(
        "--refine_interaction", choices=("learned", "uniform", "random_neighbors"),
        default="learned",
    )
    model.add_argument("--refine_random_neighbors", type=int, default=8)
    model.add_argument("--refine_max_full_attn", type=int, default=64)
    model.add_argument("--ema_alpha", type=float, default=0.3)
    model.add_argument("--learnable_ema", type=boolean, default=True)
    model.add_argument("--ema_per_channel", type=boolean, default=False)
    model.add_argument("--use_decomp", type=boolean, default=True)
    model.add_argument("--use_temporal_extractor", type=boolean, default=True)
    model.add_argument("--temporal_kernels", default="3,5,7")
    model.add_argument("--temporal_gate_init", type=float, default=-4.0)
    model.add_argument("--temporal_max_scale", type=float, default=0.05)
    model.add_argument("--temporal_low_dim_threshold", type=int, default=400)
    model.add_argument("--temporal_low_dim_max_scale", type=float, default=1.0)
    model.add_argument("--temporal_low_dim_gate_init", type=float, default=-2.0)
    model.add_argument("--use_trend", type=boolean, default=True)
    model.add_argument("--trend_layers", type=int, default=2)
    model.add_argument("--trend_pool_kernel", type=int, default=3)
    model.add_argument("--fusion_hidden", type=int, default=16)
    model.add_argument("--fusion_mode", choices=("mlp", "sum", "seasonal", "trend"), default="sum")

    train = parser.add_argument_group("training")
    train.add_argument("--num_workers", type=int, default=10)
    train.add_argument("--itr", type=int, default=1)
    train.add_argument("--seed", type=int, default=2024)
    train.add_argument("--train_epochs", type=int, default=10)
    train.add_argument("--batch_size", type=int, default=32)
    train.add_argument("--warmup_epochs", type=int, default=0)
    train.add_argument("--patience", type=int, default=-1, help="-1 disables early stopping")
    train.add_argument("--learning_rate", type=float, default=1e-4)
    train.add_argument("--loss", choices=("MSE",), default="MSE")
    train.add_argument("--lradj", choices=("type1", "type2", "multistep"), default="type1")
    train.add_argument("--use_amp", action="store_true")
    train.add_argument("--use_gpu", type=boolean, default=True)
    train.add_argument("--cpu", action="store_false", dest="use_gpu")
    train.add_argument("--device", type=int, default=0, help="visible CUDA device index")
    train.add_argument("--max_train_batches", type=int, default=0, help="training batch cap, 0 for all")
    train.add_argument("--max_eval_batches", type=int, default=0, help="evaluation batch cap, 0 for all")

    diagnostic = parser.add_argument_group("diagnostics")
    diagnostic.add_argument("--partial_start_index", type=int, default=0)
    diagnostic.add_argument("--partial_channels", type=int, default=-1)
    diagnostic.add_argument(
        "--channel_order", choices=("original", "reverse", "block", "block_shuffle", "random"),
        default="original",
    )
    diagnostic.add_argument("--channel_order_seed", type=int, default=2024)
    diagnostic.add_argument("--channel_block_size", type=int, default=32)
    diagnostic.add_argument("--perturb_split", default="test", help="comma-separated splits, all or none")
    diagnostic.add_argument("--input_perturb_seed", type=int, default=2024)
    shifts = diagnostic.add_mutually_exclusive_group()
    shifts.add_argument("--channel_time_shift_max", type=int, default=0)
    shifts.add_argument("--global_time_shift_max", type=int, default=0)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.model = MODEL_NAMES[args.model]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.model_id):
        parser.error("--model_id must be a run label using letters, numbers, dots, dashes or underscores")
    for name in ("seq_len", "pred_len", "enc_in", "d_model", "e_layers", "ssm_expand", "r_ff",
                 "refine_heads", "trend_layers", "trend_pool_kernel",
                 "fusion_hidden", "train_epochs", "batch_size", "itr", "channel_block_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    for name in ("num_workers", "device", "max_train_batches", "max_eval_batches",
                 "global_time_shift_max", "channel_time_shift_max", "partial_start_index",
                 "refine_layers", "refine_max_full_attn"):
        if getattr(args, name) < 0:
            parser.error(f"--{name} must be non-negative")
    for name in ("seed", "input_perturb_seed", "channel_order_seed"):
        if not 0 <= getattr(args, name) < 2**32:
            parser.error(f"--{name} must be between 0 and 2**32 - 1")
    if not 0 <= args.label_len <= args.seq_len:
        parser.error("--label_len must be between 0 and --seq_len")
    if not 0 <= args.warmup_epochs < args.train_epochs:
        parser.error("--warmup_epochs must be smaller than --train_epochs")
    if args.use_refinement and args.refine_layers and args.d_model % args.refine_heads:
        parser.error("--d_model must be divisible by --refine_heads")
    if args.use_amp and not args.use_gpu:
        parser.error("--use_amp requires CUDA")
    if not set(args.perturb_split.replace(",", " ").split()) <= {"train", "val", "test", "all", "none"}:
        parser.error("--perturb_split must use train, val, test, all or none")
    if args.data == "PEMS":
        if args.use_mark or args.features != "M":
            parser.error("PEMS uses --features M with calendar marks disabled")
        try:
            args.pems_train_ratio, args.pems_valid_ratio = pems_ratios(
                args.pems_train_ratio, args.pems_valid_ratio
            )
        except ValueError as error:
            parser.error(str(error))
    return args


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_name(args, iteration):
    return (
        f"{args.model_id}_{args.model}_{args.data}_ft{args.features}"
        f"_sl{args.seq_len}_pl{args.pred_len}_s{args.seed}_r{iteration}"
    )


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(vars(args), default=str, sort_keys=True), flush=True)
    if args.dry_run:
        return

    from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast

    set_seed(args.seed)
    for iteration in range(args.itr if args.is_training else 1):
        setting = run_name(args, iteration)
        experiment = Exp_Long_Term_Forecast(args)
        if args.is_training:
            print(f"Training {setting}", flush=True)
            experiment.train(setting)
        experiment.test(setting)


if __name__ == "__main__":
    main()
