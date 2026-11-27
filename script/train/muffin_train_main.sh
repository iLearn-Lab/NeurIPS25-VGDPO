#!/bin/bash

echo "----------Start Muffin (BEiT3) VG-DPO Training----------"

# hyperparameters
vg_lambda="${1:-0.8}"  # lambda
vg_mosaic_size="${2:-32}"
vg_visual_contrast_weight="${3:-0.0}"  # gamma
halluc_threshold="${4:-0.7}"  # eta

# paths
task_name=muffin_13b_DPO
exp_name="your_exp_name"  # Change this to your desired experiment name.
ckpt="./models/Muffin-13B"  
raw_data_path=""
data_dir=$raw_data_path

echo "exp_name: "$exp_name
echo "raw_data_path: "$raw_data_path
export WANDB_MODE=disabled
export PYTHONPATH=./:$PYTHONPATH
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="./hf_cache"
export HF_DATASETS_CACHE="./hf_cache/datasets"

deepspeed --num_gpus 8 muffin/train/train_muffin_dpo.py \
    --deepspeed script/zero2.json \
    --model_name_or_path $ckpt \
    --model_type muffin \
    --raw_data_path $raw_data_path \
    --data_dir $data_dir \
    --image_folder not_used \
    --vision_tower beit3_large_patch16_448 \
    --num_query 64 \
    --mm_use_im_start_end True \
    --mm_use_im_patch_token True \
    --mm_projector_type linear \
    --mm_vision_select_layer -2 \
    --tune_mm_mlp_adapter False \
    --fully_tune True \
    --image_aspect_ratio square \
    --bf16 True \
    --output_dir checkpoint/$task_name-$exp_name \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --max_steps -1 \
    --evaluation_strategy "no" \
    --save_strategy "epoch" \
    --save_only_model True \
    --data_source_names '' \
    --data_source_weights 1 \
    --learning_rate 1e-6 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "constant_with_warmup" \
    --logging_steps 2 \
    --logging_dir checkpoint/$task_name-$exp_name/log \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --task DPO \
    --report_to "tensorboard" \
    --run_name $exp_name \
    --dataloader_num_workers 4 \
    --dpo_use_average False \
    --dpo_token_weighted False \
    --dpo_token_weight 1.0 \
    --dpo_beta 0.1 \
    --dpo_alpha 0.0 \
    --use_vg_dpo True \
    --vg_lambda $vg_lambda \
    --vg_mosaic_size $vg_mosaic_size \
    --vg_visual_contrast_weight $vg_visual_contrast_weight \
    --halluc_threshold $halluc_threshold \
    --shuffle_data True \
    --probe_monitor True \
    --probe_data_path $raw_data_path \
    --probe_sample_size 200 \
    --probe_eval_steps 10 2>&1 | tee log_muffin.txt

find checkpoint/$task_name-$exp_name -maxdepth 1 -type f -delete
