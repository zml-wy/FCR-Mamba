# FCR-Mamba

**FCR-Mamba: EMA-Based Temporal Decoupling and Contextual Token Refinement for High-Dimensional Multivariate Forecasting**

FCR-Mamba is a graph-free variable-token forecaster for multivariate time series. It combines local temporal feature extraction with cross-variable context modeling, so one model can use both the history of each sensor and information shared across sensors.

## Architecture

1. **EMA-based temporal decoupling.** RevIN normalizes each input window. An exponential moving average (EMA) separates a smooth trend from the residual. A lightweight channel-wise head forecasts the trend. Before tokenization, gated depthwise convolutions with kernels 3, 5, and 7 extract short-range structure from each residual history.
2. **Contextual token refinement.** The residual branch embeds each variable history as one token, optionally appends calendar tokens, and encodes the token sequence with a bidirectional selective state-space model. Contextual refinement then mixes information across tokens using full attention for small token counts and kernelized linear attention for larger counts. The residual head projects only the value tokens to the forecast horizon. The model combines the branch forecasts and reverses RevIN.

## Installation

The reference GPU environment uses Python 3.11, PyTorch 2.5.1 with CUDA 12.1, and Mamba 2.3.0. Run the benchmark scripts on Linux x86-64 with an NVIDIA GPU and a driver that supports CUDA 12.1. The environment helper installs PyTorch and the matching CUDA extension wheels from their upstream releases. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v251) · [Mamba 2.3.0 release](https://github.com/state-spaces/mamba/releases/tag/v2.3.0)

Run these commands from the repository root.

```bash
bash create_env.sh
conda activate fcr-mamba
python run.py --help
```

For small CPU checks, run `bash create_env.sh cpu`, activate `fcr-mamba-cpu`, and pass `--cpu` to `run.py`. The CPU path uses a differentiable PyTorch reference scan.

## Data preparation

Download and arrange the seven benchmark files under `./dataset/` using the paths in the dataset guide. [Download sources and file layout](dataset/README.md)

Traffic and Electricity use chronological 70/10/20 training, validation, and test splits. ETTh1 uses the standard fixed ETT split. PEMS03, PEMS04, PEMS07, and PEMS08 use chronological 70/10/20 splits with windows drawn wholly within each split. The loaders fit their scalers only on training rows. PEMS uses no calendar tokens (`D = 0`). Traffic, Electricity, and ETTh1 use calendar marks via their frozen profiles.

## Train and evaluate

Run the forecasting scripts below from the repository root. Each script supports `--dry-run` to print its commands without loading data or using a GPU. Use `GPU` to select a visible CUDA device, `PYTHON_BIN` to choose a Python executable, `NUM_WORKERS` to set the number of data loader workers, and `SEEDS` to run a space-separated list of random seeds. The default seed is `2024`.

```bash
bash scripts/forecasting/pems08.sh --dry-run
GPU=0 PYTHON_BIN=python SEEDS="2024 2025 2026" bash scripts/forecasting/pems08.sh
```

### Forecasting

All profiles use 96 input steps. Forecast horizons are 96, 192, 336, and 720 steps for Traffic, Electricity, and ETTh1, and 12, 24, 48, and 96 steps for PEMS. Use `PRED_LENS` to select horizons from a profile for a smaller run.

```bash
bash scripts/forecasting/traffic.sh
bash scripts/forecasting/pems03.sh
bash scripts/forecasting/pems04.sh
bash scripts/forecasting/pems07.sh
bash scripts/forecasting/pems08.sh
bash scripts/forecasting/ecl.sh
bash scripts/forecasting/etth1.sh
```

The scripts train each trial, choose a checkpoint using validation loss, and report test MSE and MAE on standardized values. Per-trial metrics are written under `./results/forecasting/` and checkpoints under `./checkpoints/forecasting/`. For checkpoint-only evaluation, copy a printed command and set `--is_training 0` while keeping the same model ID and trial configuration.

For the FCR-Mamba runs in the matched-seed comparison, set `SEEDS="2024 2025 2026 2027 2028"` and use `PRED_LENS=96` for ETTh1, ECL, and PEMS08, and `PRED_LENS=720` for Traffic.

ECL-192, ECL-336, ETTh1-192, ETTh1-336, and ETTh1-720 reuse their dataset-wide profiles.

## Command-line options

Use `python run.py --help` for the full interface. The scripts provide the dataset-specific widths, depths, batch sizes, and learning rates.

| Option | Purpose |
| --- | --- |
| `--model FCR_Mamba` | Select FCR-Mamba, the default model. `TimesMamba` is a compatibility alias. |
| `--data`, `--root_path`, `--data_path` | Choose the dataset loader, directory, and file. |
| `--seq_len`, `--pred_len`, `--enc_in` | Set input length, forecast horizon, and number of variables. |
| `--use_mark`, `--mark_drop_prob` | Append calendar tokens and randomly mask calendar features during training. |
| `--ema_alpha`, `--learnable_ema` | Set EMA smoothing and choose fixed or trainable smoothing. |
| `--use_decomp`, `--fusion_mode` | Toggle trend/residual separation and choose how forecasts are combined. |
| `--use_temporal_extractor`, `--temporal_kernels` | Toggle the residual temporal extractor and set its kernel sizes. |
| `--use_refinement`, `--refine_layer_fusion` | Toggle contextual refinement and choose its layer output fusion. |
| `--pems_train_ratio`, `--pems_valid_ratio` | Override the PEMS split. These take precedence over `PEMS_TRAIN_RATIO` and `PEMS_VALID_RATIO`. |
| `--seed`, `--checkpoints`, `--results_dir` | Set the random seed and output directories. |
| `--is_training 0` | Load the selected checkpoint and evaluate it. |
| `--dry-run`, `--cpu` | Inspect the resolved options or run the reference implementation on CPU. |

## Acknowledgments

The implementation builds on the selective scan from [Mamba](https://github.com/state-spaces/mamba) and research on variable-token state-space forecasting from [S-Mamba](https://github.com/wzhwzhwzh0921/S-D-Mamba). We thank [Time-Series-Library](https://github.com/thuml/Time-Series-Library), [iTransformer](https://github.com/thuml/iTransformer), and [RevIN](https://github.com/ts-kim/RevIN) for their benchmark resources and implementation components.

## License

The project retains the S-Lab License 1.0, which permits non-commercial use and redistribution under its terms. [Project license](LICENSE) · [Third-party notices](ThirdPartyNotices.txt)

## Citation

Complete the publication details in this BibTeX template when the bibliographic record is available.

```bibtex
@inproceedings{fcrmamba,
  title     = {{FCR-Mamba}: EMA-Based Temporal Decoupling and Contextual Token Refinement for High-Dimensional Multivariate Forecasting},
  author    = {AUTHOR LIST},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {PUBLICATION YEAR}
}
```
