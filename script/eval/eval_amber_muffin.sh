#!/bin/bash

# ================= Muffin AMBER Evaluation =================
export NLTK_DATA=./nltk_data

# 1. Model checkpoint path
ckpt_path="${1:-none}"

# 2. GPU configuration
gpu_id="0,1,2,3,4,5,6,7"

# 3. Dataset directory
data_dir="dataset/amber"
# ===========================================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}
base_name=$(echo "$ckpt_path" | awk -F/ '{print $(NF-2) "/" $(NF-1) "/" $NF}')

mkdir -p "${data_dir}/model_output"

answer_file=${data_dir}/model_output/${base_name}_output.json
current_time=$(date "+%Y-%m-%d--%H-%M-%S")
log_file=${ckpt_path}/amber_muffin_${current_time}.log

echo "================ Muffin AMBER Info ================"
echo "Ckpt Path:   "$ckpt_path
echo "GPU List:    "$gpu_id" (${num_gpus} GPUs)"
echo "Answer File: "$answer_file
echo "===================================================="

chunk_counter=-1
for i in "${gpu_list[@]}"; do
    ((chunk_counter++))
    echo "===> Launching on GPU ${i} ... Chunk ID ${chunk_counter}"
    sleep 2

    CUDA_VISIBLE_DEVICES=$i \
    PYTHONPATH=./:$PYTHONPATH \
    HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python muffin/eval/inference_amber_muffin.py \
        --num-chunks $num_gpus \
        --chunk-idx $chunk_counter \
        --model-path $ckpt_path \
        --question-file ${data_dir}/data/query/query_all_shuffled.json \
        --answers-file $answer_file \
        --num_beams 1 &
done

echo "Waiting for all processes to finish..."
wait

echo "Merging results..."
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
