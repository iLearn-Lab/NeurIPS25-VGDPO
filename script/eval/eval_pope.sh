#!/bin/bash

# ================= Configuration =================
# 1. Your model path
ckpt_path="${1:-none}"
# 2. Base model path (usually set to "none" for full fine-tuning)
# If you are using LoRA fine-tuning, set this to the original base weights path
base_path="none"

# 2. Path to the extracted COCO 2014 val set
image_dir="./dataset/pope/val2014"

# 3. Directory containing the POPE JSON files
pope_label_dir="./dataset/pope/coco_output"

# 4. GPU configuration
gpu_id="0,1,2,3,4,5,6,7" 
# ============================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}
base_name=$(echo "$ckpt_path" | awk -F/ '{print $(NF-2) "/" $(NF-1) "/" $NF}')

# Prepare the output directory
output_dir="dataset/pope/model_output/${base_name}"
mkdir -p "$output_dir"
current_time=$(date "+%Y-%m-%d--%H-%M-%S")
log_file=${ckpt_path}/pope_${current_time}_all.log

echo "================ Run POPE Info ================" | tee -a $log_file
echo "Ckpt Path:  "$ckpt_path | tee -a $log_file
echo "GPU List:   "$gpu_id | tee -a $log_file
echo "===============================================" | tee -a $log_file

# Run the three difficulty splits in a loop
for split in "adversarial" "popular" "random"; do
    question_file="${pope_label_dir}/coco_pope_${split}.json"
    answer_file="${output_dir}/pope_answers_${split}.jsonl"

    echo "" | tee -a $log_file
    echo ">>>>>> Starting [${split}] subset..." | tee -a $log_file
    
    chunk_counter=-1
    for i in "${gpu_list[@]}"; do
        ((chunk_counter++))
        CUDA_VISIBLE_DEVICES=$i \
        PYTHONPATH=./:$PYTHONPATH \
        HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
        python muffin/eval/inference_pope.py \
            --model-path $ckpt_path \
            --model-base $base_path \
            --image-folder $image_dir \
            --question-file $question_file \
            --answers-file $answer_file \
            --conv-mode llava_v1 \
            --num-chunks $num_gpus \
            --chunk-idx $chunk_counter &
    done

    wait

    echo "Merging chunk files for [${split}]..." | tee -a $log_file
    PYTHONPATH=./:$PYTHONPATH \
    python utils/merge_pope_data.py \
        --answers-file $answer_file \
        --num-chunks $num_gpus

    echo "Evaluating [${split}]..." | tee -a $log_file
    PYTHONPATH=./:$PYTHONPATH \
    python eval/eval_pope.py \
        --ans_file $answer_file \
        --label_file $question_file \
        | tee -a $log_file
        
    # Remove intermediate chunk files to keep the directory tidy
    rm ${output_dir}/pope_answers_${split}.jsonl_*.jsonl
done

echo "POPE Evaluation completely finished! Logs saved to $log_file"
