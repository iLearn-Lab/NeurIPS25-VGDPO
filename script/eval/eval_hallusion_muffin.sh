#!/bin/bash

# ================= Muffin HallusionBench Evaluation =================
# 1. Model checkpoint path
ckpt_path="${1:-none}"

# 2. OpenAI API key
openai_key="your_openai_api_key_here"

# 3. GPU configuration
gpu_id="0,1,2,3,4,5,6,7"

# 4. Dataset directory
data_dir="dataset/hallusion_bench"
# ====================================================================

IFS=',' read -r -a gpu_list <<< "${gpu_id}"
num_gpus=${#gpu_list[@]}

base_name="${ckpt_path}"
current_time=$(date "+%Y-%m-%d--%H-%M-%S")
run_dir=${data_dir}/model_output/${base_name}/${current_time}
answer_file=${run_dir}/output.json
log_file=${ckpt_path}/hallusion_muffin_${current_time}.log

mkdir -p "${run_dir}"

echo "================ Muffin HallusionBench Info ================"
echo "Log File:    "$log_file
echo "Ckpt Path:   "$ckpt_path
echo "GPU List:    "$gpu_id" (${num_gpus} GPUs)"
echo "Answer File: "$answer_file
echo "============================================================"

chunk_counter=-1
for i in "${gpu_list[@]}"; do
    ((chunk_counter++))
    echo "===> Launching on GPU ${i} ... Chunk ID ${chunk_counter}"
    sleep 2

    CUDA_VISIBLE_DEVICES=$i \
    PYTHONPATH=./:$PYTHONPATH \
    HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
    python muffin/eval/inference_hallusion_muffin.py \
        --model-path $ckpt_path \
        --question-file ${data_dir}/HallusionBench.json \
        --image-path $data_dir \
        --answers-file ${answer_file%.json}${chunk_counter}.json \
        --num-chunks $num_gpus \
        --chunk-idx $chunk_counter \
        --num_beams 1 &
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
