# Benchmark data

Download the public benchmark files and place them at the paths below, relative to the repository root. Keep the original row and column order.

| Dataset | Variables | Expected file |
| --- | ---: | --- |
| Traffic | 862 | `./dataset/traffic/traffic.csv` |
| Electricity (ECL) | 321 | `./dataset/electricity/electricity.csv` |
| ETT-small (ETTh1) | 7 | `./dataset/ETT-small/ETTh1.csv` |
| PEMS03 | 358 | `./dataset/PEMS-SF/PEMS03/PEMS03.npz` |
| PEMS04 | 307 | `./dataset/PEMS-SF/PEMS04/PEMS04.npz` |
| PEMS07 | 883 | `./dataset/PEMS-SF/PEMS07/PEMS07.npz` |
| PEMS08 | 170 | `./dataset/PEMS-SF/PEMS08/PEMS08.npz` |

- Download Traffic, Electricity and ETTh1 from the official Time-Series-Library collection. Each file is available in its corresponding subdirectory. [Dataset collection on Hugging Face](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/main) · [Time-Series-Library data preparation](https://github.com/thuml/Time-Series-Library?tab=readme-ov-file#prepare-data)
- Download and extract the iTransformer dataset archive for the four PEMS forecasting datasets. Copy each `PEMS*.npz` file from the archive's `PEMS` directory to its own subdirectory shown above. [Official iTransformer archive on Google Drive](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link) · [iTransformer usage](https://github.com/thuml/iTransformer?tab=readme-ov-file#usage)

The CSV files contain a `date` column followed by the series. The PEMS archives contain a `data` array with shape `[time, sensors, features]`. The loader uses the first feature (traffic flow). The `PEMS-SF` directory name here is a path convention for these four forecasting benchmarks.

After placing the files, run the corresponding script from the repository root, for example `bash scripts/forecasting/pems08.sh`.
