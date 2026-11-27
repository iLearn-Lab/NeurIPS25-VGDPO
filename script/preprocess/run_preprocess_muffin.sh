#!/bin/bash

echo "========== Muffin (BEiT3) preprocessing: computing reference model logps =========="

# ============ Path Configuration ============
model_path="./models/Muffin-13B"
vision_tower="beit3_large_patch16_448"
raw_data_path="./dataset/topic-overwrite-6k"
output_dir="./dataset/topic-overwrite-6k-withlogp-vg-mdpo-32-muffin"

# ============ Hyperparameters ============
mosaic_size=32
num_query=64
num_gpus=4

# ============ Environment Variables ============
export PYTHONPATH=./:$PYTHONPATH
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export HF_HOME="./hf_cache"
export HF_DATASETS_CACHE="./hf_cache/datasets"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "model_path: $model_path"
echo "vision_tower: $vision_tower"
echo "raw_data_path: $raw_data_path"
echo "output_dir: $output_dir"
echo "mosaic_size: $mosaic_size"
echo "num_query: $num_query"
echo "num_gpus: $num_gpus"

# ============ Run Preprocessing ============
deepspeed --num_gpus $num_gpus script/preprocess/compute_ref_logps_muffin.py \
    --model_name_or_path $model_path \
    --vision_tower $vision_tower \
    --raw_data_path $raw_data_path \
    --output_dir $output_dir \
    --model_max_length 2048 \
    --num_query $num_query \
    --mm_use_im_start_end True \
    --mosaic_size $mosaic_size \
    --bf16 True

echo "========== Muffin preprocessing complete =========="
