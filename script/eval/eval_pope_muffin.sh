#!/bin/bash

# ================= Muffin POPE Evaluation =================
# 1. Model path
ckpt_path="${1:-none}"

# 2. COCO 2014 val path
image_dir="./dataset/pope/val2014"

# 3. Directory containing the POPE JSON files
pope_label_dir="./dataset/pope/coco_output"

# 4. GPU configuration
gpu_id="0,1,2,3,4,5,6,7"
# ==========================================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}
base_name=$(echo "$ckpt_path" | awk -F/ '{print $(NF-2) "/" $(NF-1) "/" $NF}')

current_time=$(date "+%Y-%m-%d--%H-%M-%S")
output_dir="dataset/pope/model_output/${base_name}/${current_time}"
mkdir -p "$output_dir"
log_file=${ckpt_path}/pope_muffin_${current_time}.log

echo "================ Muffin POPE Info ================" | tee -a $log_file
echo "Ckpt Path:  "$ckpt_path | tee -a $log_file
echo "GPU List:   "$gpu_id | tee -a $log_file
echo "==================================================" | tee -a $log_file

for split in "adversarial"; do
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
        python muffin/eval/inference_pope_muffin.py \
            --model-path $ckpt_path \
            --image-folder $image_dir \
            --question-file $question_file \
            --answers-file $answer_file \
            --num-chunks $num_gpus \
            --chunk-idx $chunk_counter &
    done

    wait

    # Merge chunk files (`inference_pope_muffin.py` outputs `xxx_chunk${idx}.jsonl`)
    > "$answer_file"
    for idx in $(seq 0 $((num_gpus - 1))); do
        chunk_file="${answer_file%.jsonl}_chunk${idx}.jsonl"
        if [ -f "$chunk_file" ]; then
            cat "$chunk_file" >> "$answer_file"
            rm "$chunk_file"
        fi
    done

    echo "Evaluating [${split}]..." | tee -a $log_file
    PYTHONPATH=./:$PYTHONPATH \
    python eval/eval_pope.py \
        --ans_file $answer_file \
        --label_file $question_file \
        | tee -a $log_file
done

echo "Muffin POPE Evaluation done! Logs: $log_file"
