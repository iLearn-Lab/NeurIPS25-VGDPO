#!/bin/bash

export NLTK_DATA=./nltk_data

# ================= Configuration (edit parameters here) =================

# 1. Model checkpoint path (change this to the model directory you want to evaluate)
ckpt_path="${1:-none}"
# 2. Base model path (usually set to "none" for full fine-tuning)
# If you are using LoRA fine-tuning, set this to the original base weights path
base_path="none"

# 3. GPU IDs to use
gpu_id="0,1,2,3,4,5,6,7" 

# 4. Root directory of the Amber dataset
data_dir="dataset/amber"

# ==============================================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}

# Automatically extract the model name from the path for naming output files
# For example, extract `llava15...` from `checkpoint/llava15...`
# This assumes a fairly standard path structure; if extraction is wrong, set `base_name="my_model"` manually
base_name=$(echo "$ckpt_path" | awk -F/ '{print $(NF-2) "/" $(NF-1) "/" $NF}')

# Ensure the output directory exists
mkdir -p "${data_dir}/model_output"

answer_file=${data_dir}/model_output/${base_name}_output.json
current_time=$(date "+%Y-%m-%d--%H-%M-%S")
log_file=${ckpt_path}/amber_${current_time}.log

echo "================ Run Information ================"
echo "Log File:    "$log_file
echo "Ckpt Path:   "$ckpt_path
echo "Base Path:   "$base_path
echo "Data Dir:    "$data_dir
echo "GPU List:    "$gpu_id
echo "Answer File: "$answer_file
echo "================================================="

chunk_counter=-1
for i in "${gpu_list[@]}"; do
    ((chunk_counter++))
    echo "===> Launching on GPU ${i} ... Chunk ID ${chunk_counter}"
    
    # Add a short delay to avoid concurrent startup conflicts
    sleep 2
    
    CUDA_VISIBLE_DEVICES=$i \
    PYTHONPATH=./:$PYTHONPATH \
    HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python muffin/eval/inference_amber_data.py \
        --num-chunks $num_gpus \
        --chunk-idx $chunk_counter \
        --model-path $ckpt_path \
        --model-base $base_path \
        --question-file ${data_dir}/data/query/query_all_shuffled.json \
        --answers-file $answer_file \
        --temperature 0.7 \
        --conv-mode llava_v1 \
        --num_beams 3 &
done

echo "Waiting for all processes to finish..."
wait

echo "All inference processes finished. Merging results..."

PYTHONPATH=./:$PYTHONPATH \
python utils/merge_json_data.py \
    --answers-file $answer_file \
    --num $num_gpus

echo "Evaluating results..."

PYTHONPATH=./:$PYTHONPATH \
python eval/eval_amber.py \
    --inference_data $answer_file \
    --evaluation_type a \
    | tee $log_file

echo "Done! Check results in $log_file"
