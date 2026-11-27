#!/bin/bash

# ================= Configuration (edit parameters here) =================
# 1. Model checkpoint path
ckpt_path="${1:-none}"

# 2. Base model path (usually set to "none" for full fine-tuning)
base_path="none"

# 3. OpenAI API key
openai_key="your openai api key"

# 4. GPU IDs to use (comma-separated for multi-GPU inference)
gpu_id="0,1,2,3,4,5,6,7"

# 5. Conversation mode
conv_mode="llava_v1"

# 6. Dataset directory
data_dir="dataset/hallusion_bench"
# ===============================================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}

base_name="${ckpt_path}"
answer_file_name=${base_name}
current_time=$(date "+%Y-%m-%d--%H-%M-%S")
run_dir=${data_dir}/model_output/${answer_file_name}/${current_time}
answer_file=${run_dir}/output.json
log_file=${ckpt_path}/hallusion_bench_${current_time}.log

mkdir -p "${run_dir}"

echo "================ Run Information ================"
echo "Log File:    "$log_file
echo "Ckpt Path:   "$ckpt_path
echo "Data Dir:    "$data_dir
echo "GPU List:    "$gpu_id" (${num_gpus} GPUs)"
echo "Conv Mode:   "$conv_mode
echo "Answer File: "$answer_file
echo "================================================="

# Multi-GPU parallel inference: each GPU processes one chunk
chunk_counter=-1
for i in "${gpu_list[@]}"; do
    ((chunk_counter++))
    echo "===> Launching on GPU ${i} ... Chunk ID ${chunk_counter}"

    sleep 2

    CUDA_VISIBLE_DEVICES=$i \
    PYTHONPATH=./:$PYTHONPATH \
    HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python muffin/eval/inference_hallusion_bench.py \
        --model-path $ckpt_path \
        --question-file ${data_dir}/HallusionBench.json \
        --image-path $data_dir \
        --answers-file ${answer_file%.json}${chunk_counter}.json \
        --model-base $base_path \
        --num-chunks $num_gpus \
        --chunk-idx $chunk_counter \
        --temperature 0.0 \
        --conv-mode $conv_mode \
        --num_beams 3 &
done

echo "Waiting for all inference processes to finish..."
wait

echo "All inference processes finished. Merging results..."

PYTHONPATH=./:$PYTHONPATH \
python utils/merge_json_data.py \
    --answers-file $answer_file \
    --num $num_gpus \
    --answers-type none

echo "========>Done generating answers<========"

echo "========>Start evaluating answers<========"


(PYTHONPATH=./:$PYTHONPATH \
python eval/hallusion_evaluation.py \
    --apikey $openai_key \
    --base-path ${run_dir} \
    --answers-file ${answer_file} \
    --output-path ${run_dir}/score.jsonl \
&& cat ${run_dir}/score.jsonl | tee $log_file) &
