#!/bin/bash

echo "----------Start llava15_train----------"

# hyperparameters
vg_tau="${1:-10.0}"
vg_alpha="${2:-0.0}"
vg_lambda="${3:-1.0}" # Keep fixed
vg_lambda_chosen=1.0 # Unused
vg_mosaic_size="${4:-256}" # For later experiments
vg_visual_contrast_weight="${5:-1.0}" # For later experiments
halluc_threshold="${6:-0.7}"

# Make sure these paths match your local setup
task_name=llava15_13b_DPO
exp_name="your_exp_name"  # Change this to your desired experiment name.
# exp_name=260410/test
ckpt="./models/llava-v1.5-13b"  # Your local LLaVA path
raw_data_path="" # Your dataset path
data_dir=$raw_data_path

echo "exp_name: "$exp_name
echo "raw_data_path: "$raw_data_path
export WANDB_MODE=disabled
export PYTHONPATH=./:$PYTHONPATH
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="./hf_cache"
export HF_DATASETS_CACHE="./hf_cache/datasets"

deepspeed --num_gpus 8 muffin/train/train_llava15.py \
    --deepspeed script/zero2.json \
    --model_name_or_path $ckpt \
    --raw_data_path $raw_data_path \
    --data_dir $data_dir \
    --image_folder not_used \
    --vision_tower "./models/clip-vit-large-patch14-336" \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --fully_tune True \
    --image_aspect_ratio pad \
    --bf16 True \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --output_dir checkpoint/$task_name-$exp_name \
    --num_train_epochs 2 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --max_steps -1 \
    --evaluation_strategy "no" \
    --save_strategy "epoch" \
    --save_only_model True \
    --data_source_names '' \
    --data_source_weights 1 \
    --learning_rate 1e-6 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type "cosine" \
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
    --ancpo_lambda 0.0 \
    --ancpo_delta 0.0 \
    --use_pvi_dpo False \
    --pvi_gamma 0.0 \
    --use_vg_dpo True \
    --vg_tau $vg_tau \
    --vg_alpha $vg_alpha \
    --vg_lambda $vg_lambda \
    --vg_lambda_chosen $vg_lambda_chosen \
    --vg_mosaic_size $vg_mosaic_size \
    --vg_visual_contrast_weight $vg_visual_contrast_weight \
    --halluc_threshold $halluc_threshold \
    --shuffle_data True \
    --probe_monitor True \
    --probe_sample_size 200 \
    --probe_eval_steps 10 \
    --probe_data_path $raw_data_path 2>&1 | tee log.txt

    # --lr_scheduler_type "cosine" \
    # --lr_scheduler_type "constant" \

find checkpoint/$task_name-$exp_name -maxdepth 1 -type f -delete



