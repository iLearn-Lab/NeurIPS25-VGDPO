#!/bin/bash

# ================= Configuration (edit parameters here) =================
# 1. Model checkpoint path

ckpt_path="${1:-none}"

# 2. Base model path (usually set to "none" for full fine-tuning)
base_path="none"

# 3. OpenAI API key (required for evaluation)
openai_key="your openai api key"

# 4. GPU IDs to use (comma-separated for multi-GPU execution)
gpu_id="0,1,2,3,4,5,6,7"

# 5. Dataset directory
data_dir="dataset/mmhal"
# ===============================================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}

# Extract `base_name` from the path automatically (keep original logic)
base_name=$(echo "$ckpt_path" | awk -F/ '{print $(NF-2) "/" $(NF-1) "/" $NF}')
answer_file=${data_dir}/model_output/${base_name}.jsonl
q_file=${data_dir}/mmhal-bench_with_image.jsonl
template_file=${data_dir}/mmhal-bench_answer_template.json
current_time=$(date "+%Y-%m-%d--%H-%M-%S")
log_file=${ckpt_path}/mmhal_scores_${current_time}.log
# gpt_model="gpt-4-1106-preview"  # gpt-4, gpt-4-turbo, gpt-4-1106-preview
gpt_model="gpt-4.1-2025-04-14"  # gpt-4, gpt-4-turbo, gpt-4-1106-preview

echo "================ MMHal Info ================"
echo "log_file:    "$log_file
echo "ckpt_path:   "$ckpt_path
echo "data_dir:    "$data_dir
echo "GPU List:    "$gpu_id" (${num_gpus} GPUs)"
echo "answer_file: "$answer_file
echo "============================================"

mkdir -p "$(dirname $answer_file)"

# Multi-GPU parallel inference
chunk_counter=-1
for i in "${gpu_list[@]}"; do
    ((chunk_counter++))
    echo "===> Launching on GPU ${i} ... Chunk ID ${chunk_counter}"
    sleep 2

    CUDA_VISIBLE_DEVICES=$i \
    PYTHONPATH=./:$PYTHONPATH \
    HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python ./muffin/eval/muffin_vqa.py \
        --model-path $ckpt_path \
        --question-file $q_file \
        --answers-file ${answer_file%.jsonl}_chunk${chunk_counter}.jsonl \
        --model-base $base_path \
        --num-chunks $num_gpus \
        --chunk-idx $chunk_counter \
        --temperature 0.0 \
        --conv-mode llava_v1 \
        --num_beams 3 &
done

echo "Waiting for all inference processes to finish..."
wait

echo "Merging results..."
> "$answer_file"
for idx in $(seq 0 $((num_gpus - 1))); do
    chunk_file="${answer_file%.jsonl}_chunk${idx}.jsonl"
    if [ -f "$chunk_file" ]; then
        cat "$chunk_file" >> "$answer_file"
        rm "$chunk_file"
    fi
done

echo "========>Done generating answers<========"


echo "========>Start evaluating answers<========"

PYTHONPATH=./:$PYTHONPATH \
python ./eval/change_mmhal_predict_template.py \
    --response-template $template_file \
    --answers-file $answer_file \
    --save-file $answer_file.template.json

PYTHONPATH=./:$PYTHONPATH \
python eval/eval_gpt_mmhal.py \
    --response $answer_file.template.json \
    --evaluation $answer_file.mmhal_test_eval.json \
    --api-key $openai_key \
    --gpt-model $gpt_model

PYTHONPATH=./:$PYTHONPATH \
python ./eval/merge_mmhal_review_with_predict.py \
    --review_path ${answer_file}.mmhal_test_eval.json \
    --predict_path ${answer_file} \
    --save_path ${answer_file}.mmhal_test_all_infos.json

PYTHONPATH=./:$PYTHONPATH \
python ./eval/summarize_gpt_mmhal_review.py ${answer_file}.mmhal_test_eval.json > ${log_file}

echo Scores are:
cat ${log_file}
echo done
