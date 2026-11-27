#!/bin/bash

echo "========== Starting preprocessing: computing reference model logps =========="

# ============ Path Configuration ============
model_path="./models/llava-v1.5-7b"
vision_tower="./models/clip-vit-large-patch14-336"
raw_data_path="./dataset/topic-overwrite-6k"
output_dir="./dataset/topic-overwrite-6k-withlogp-vg-mdpo-32-7b-ref_dt"

# ============ Hyperparameters ============
mosaic_size=32
num_gpus=4

# ============ Environment Variables ============
export PYTHONPATH=./:$PYTHONPATH
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_DATASETS_CACHE="/root/autodl-tmp/hf_cache/datasets"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "model_path: $model_path"
echo "raw_data_path: $raw_data_path"
echo "output_dir: $output_dir"
echo "mosaic_size: $mosaic_size"
echo "num_gpus: $num_gpus"

# ============ Run Preprocessing ============
deepspeed --num_gpus $num_gpus script/preprocess/compute_ref_logps.py \
    --model_name_or_path $model_path \
    --vision_tower $vision_tower \
    --raw_data_path $raw_data_path \
    --output_dir $output_dir \
    --model_max_length 2048 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --mosaic_size $mosaic_size \
    --bf16 True

echo "========== Preprocessing complete =========="
