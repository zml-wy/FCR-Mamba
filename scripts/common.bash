# Shared dataset and frozen model profiles for the forecasting scripts.

setup_experiment() {
  local script="$1"
  shift
  dry_run=false
  for option in "$@"; do
    case "$option" in
      --dry-run) dry_run=true ;;
      --help|-h) printf 'Usage: bash %s [--dry-run]\n' "$script"; exit 0 ;;
      *) printf 'Unknown option %s\n' "$option" >&2; exit 2 ;;
    esac
  done

  num_workers=${NUM_WORKERS:-8}
  read -r -a seeds <<< "${SEEDS//,/ }"
  if [[ ${#seeds[@]} -eq 0 || ! "$num_workers" =~ ^[0-9]+$ ]]; then
    printf 'Set SEEDS to a list of integers and NUM_WORKERS to a nonnegative integer.\n' >&2
    exit 2
  fi
  for seed in "${seeds[@]}"; do
    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
      printf 'Invalid seed %s\n' "$seed" >&2
      exit 2
    fi
  done

  cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
}

run_command() {
  printf 'CUDA_VISIBLE_DEVICES=%q' "$GPU"
  printf ' %q' "$@"
  printf '\n'
  if [[ "$dry_run" == false ]]; then
    CUDA_VISIBLE_DEVICES="$GPU" "$@"
  fi
}

build_runner_args() {
  local dataset="$1" pred_len="$2" seed="$3" model_id="$4"
  local data=PEMS root_path="./dataset/PEMS-SF/$dataset" data_path="$dataset.npz"
  local channels e_layers d_model r_ff refine_layers
  local dropout=0.1 learning_rate=1e-3 train_epochs=10 patience=3 ema_alpha=0.3
  local learnable_ema=false refine_layer_fusion=last
  local -a calendar_args=() split_args=() revin_args=(--revin_affine)
  dataset_batch_size=32

  case "$dataset" in
    Traffic)
      data=custom; root_path=./dataset/traffic; data_path=traffic.csv
      channels=862; e_layers=3; d_model=512; r_ff=2; refine_layers=2; patience=-1
      calendar_args=(--use_mark --mark_drop_prob 0.01)
      revin_args=()
      ;;
    ECL)
      data=custom; root_path=./dataset/electricity; data_path=electricity.csv
      channels=321; e_layers=1; d_model=256; r_ff=4; refine_layers=2; patience=-1; ema_alpha=0.5
      calendar_args=(--use_mark --mark_drop_prob 0.3)
      ;;
    ETTh1)
      data=ETTh1; root_path=./dataset/ETT-small; data_path=ETTh1.csv
      channels=7; e_layers=1; d_model=32; r_ff=4; refine_layers=2; patience=-1
      learnable_ema=true; refine_layer_fusion=learned
      calendar_args=(--use_mark --mark_drop_prob 0.3)
      ;;
    PEMS03)
      channels=358; e_layers=3; d_model=512; r_ff=2; refine_layers=3
      dataset_batch_size=16; dropout=0.2; learning_rate=5e-4; train_epochs=15; patience=5
      ;;
    PEMS04)
      channels=307; e_layers=2; d_model=256; r_ff=4; refine_layers=3; dropout=0.15
      ;;
    PEMS07)
      channels=883; e_layers=3; d_model=512; r_ff=2; refine_layers=3
      dataset_batch_size=16; learning_rate=5e-4
      ;;
    PEMS08)
      channels=170; e_layers=2; d_model=256; r_ff=4; refine_layers=2
      revin_args=()
      ;;
    *) printf 'Unknown dataset %s\n' "$dataset" >&2; return 2 ;;
  esac

  case "$data:$pred_len" in
    PEMS:12|PEMS:24|PEMS:48|PEMS:96)
      split_args=(--pems_train_ratio 0.7 --pems_valid_ratio 0.1)
      ;;
    custom:96|custom:192|custom:336|custom:720|ETTh1:96|ETTh1:192|ETTh1:336|ETTh1:720) ;;
    *) printf 'Unknown forecast horizon %s for %s\n' "$pred_len" "$dataset" >&2; return 2 ;;
  esac

  runner_args=(
    --model FCR_Mamba --model_id "$model_id"
    --data "$data" --root_path "$root_path" --data_path "$data_path"
    --features M --freq h --target OT --embed timeF
    --seq_len 96 --label_len 48 --pred_len "$pred_len"
    --enc_in "$channels"
    --e_layers "$e_layers" --d_model "$d_model" --r_ff "$r_ff" --ssm_expand 1
    --dropout "$dropout"
    --train_epochs "$train_epochs" --patience "$patience" --learning_rate "$learning_rate"
    --lradj type1 --warmup_epochs 0 --loss MSE --itr 1 --seed "$seed" --num_workers "$num_workers"
    --use_decomp true --ema_alpha "$ema_alpha" --learnable_ema "$learnable_ema"
    --ema_per_channel false --use_temporal_extractor true --temporal_kernels 3,5,7
    --temporal_gate_init -4 --temporal_max_scale 0.05 --temporal_low_dim_threshold 400
    --temporal_low_dim_max_scale 1.0 --temporal_low_dim_gate_init -2
    --use_trend true --trend_layers 2 --trend_pool_kernel 3
    --use_refinement true --refine_layers "$refine_layers" --refine_heads 4
    --refine_max_full_attn 64 --refine_interaction learned --refine_random_neighbors 8
    --refine_layer_fusion "$refine_layer_fusion" --fusion_mode sum --fusion_hidden 16
    "${revin_args[@]}" "${calendar_args[@]}" "${split_args[@]}"
  )
}

run_forecast() {
  local dataset="$1" pred_len="$2" seed="$3"
  local trial_id="${dataset}_full_p${pred_len}_s${seed}"
  build_runner_args "$dataset" "$pred_len" "$seed" "$trial_id"
  run_command "$PYTHON_BIN" -u ./run.py "${runner_args[@]}" --is_training 1 \
    --batch_size "$dataset_batch_size" --checkpoints ./checkpoints/forecasting \
    --results_dir "./results/forecasting/$trial_id"
}

forecast() {
  local dataset="$1" default_horizons="$2" pred_len seed
  shift 2
  setup_experiment "$0" "$@"
  local selected_horizons=${PRED_LENS:-$default_horizons}
  local -a horizons
  read -r -a horizons <<< "${selected_horizons//,/ }"
  for pred_len in "${horizons[@]}"; do
    for seed in "${seeds[@]}"; do
      run_forecast "$dataset" "$pred_len" "$seed"
    done
  done
}
