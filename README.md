<div align="center">
<h2 align="center"><b>From Squeezing to Grounding: Visual Guided DPO for Multimodal Hallucination Mitigation</b></h2>

<a target="_blank" href="https://github.com/Liuwq-bit">Wenqi&#160;Liu</a><sup>1</sup>,
<a target="_blank" href="https://github.com/hehongxin666">Hongxin&#160;He</a><sup>1</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=GUiPxp0AAAAJ">Yunxiao&#160;Wang</a><sup>1</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=29gP4okAAAAJ">Xuemeng&#160;Song</a><sup>2</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=1ubmm5YAAAAJ">Yupeng&#160;Hu</a><sup>1</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=im-bS2YAAAAJ">Yinwei&#160;Wei</a><sup>1</sup>
<br>
<sup>1</sup>Shandong University&#160;&#160;&#160;
<sup>2</sup>Southern University of Science and Technology
<br>

<a href='https://openreview.net/pdf?id=DdP4SoPK7L'><img src='https://img.shields.io/badge/Paper-OpenReview-red'></a>
<a href='https://github.com/Liuwq-bit/VGDPO'><img src='https://img.shields.io/badge/Code-Github-blue?logo=github'></a>
<a href='https://huggingface.co/Tanh01/VGDPO-LLaVA-1.5-7B'><img src='https://img.shields.io/badge/VGDPO-LLaVA_1.5_7B-yellow'></a>
<a href='https://huggingface.co/Tanh01/VGDPO-LLaVA-1.5-13B'><img src='https://img.shields.io/badge/VGDPO-LLaVA_1.5_13B-yellow'></a>
<a href='https://huggingface.co/Tanh01/VGDPO-Muffin-13B'><img src='https://img.shields.io/badge/VGDPO-Muffin_13B-yellow'></a>


</div>a

---

## Updates

- **[11/2026]** We release the model weights for VGDPO.
- **[11/2026]** We release the official implementation of VGDPO.
- **[09/2026]** 🎉🎉🎉 VGDPO was accepted by NeurIPS 2026! 🎉🎉🎉

---

## Introduction

We present **Visual-Guided Direct Preference Optimization (VGDPO)**, a framework for mitigating hallucinations in multimodal large language models. VGDPO uses mosaic-based visual perturbations to strengthen visual grounding during preference optimization and supports an optional visual contrast objective.

This repository provides the official implementation on two multimodal backbones:

- [LLaVA-v1.5](https://github.com/haotian-liu/LLaVA) (7B and 13B)
- [Muffin](https://github.com/RLHF-V/RLHF-V) (BEiT3, 13B)

The codebase includes reference-log-probability preprocessing, VGDPO training, probe-sample monitoring, and evaluation on POPE, MMHal-Bench, HallusionBench, and AMBER.

---

## Project Structure

```text
.
├── eval/                   # Benchmark metrics and GPT-based evaluators
│   └── data/               # Evaluation metadata
├── llava/                  # LLaVA model architecture and vision modules
├── muffin/                 # Muffin/LLaVA training, data, and inference code
├── script/
│   ├── preprocess/         # Reference-log-probability preprocessing
│   ├── train/              # LLaVA-7B, LLaVA-13B, and Muffin training
│   ├── eval/               # LLaVA and Muffin evaluation wrappers
│   └── zero*.json          # DeepSpeed ZeRO configurations
├── utils/                  # Data merging and utility functions
├── requirements.txt
└── README.md
```

---

## Installation

We recommend Python 3.10 and a CUDA environment that supports the pinned PyTorch and DeepSpeed versions.

```bash
conda create -n vgdpo python=3.10 -y
conda activate vgdpo
pip install -r requirements.txt
```

The training and evaluation scripts run Hugging Face models in offline mode by default. Download all required checkpoints before launching them.

---

## Checkpoints / Models

Download the pretrained models and place them under `./models`, or update the corresponding paths in the shell scripts.

| Model | Default local path | Link |
|---|---|---|
| LLaVA-v1.5-7B | `./models/llava-v1.5-7b` | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b) |
| LLaVA-v1.5-13B | `./models/llava-v1.5-13b` | [liuhaotian/llava-v1.5-13b](https://huggingface.co/liuhaotian/llava-v1.5-13b) |
| CLIP ViT-L/14@336 | `./models/clip-vit-large-patch14-336` | [openai/clip-vit-large-patch14-336](https://huggingface.co/openai/clip-vit-large-patch14-336) |
| Muffin-13B | `./models/Muffin-13B` | [Yirany/Muffin-13B](https://huggingface.co/Yirany/Muffin-13B) |
| all-MiniLM-L6-v2 | `./models/all-MiniLM-L6-v2` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

---

## Dataset

We sample 6K training examples from [helehan/topic-overwrite](https://huggingface.co/datasets/helehan/topic-overwrite). The scripts expect the following default layout:

| Purpose | Default local path | Source |
|---|---|---|
| Training | `dataset/topic-overwrite-6k` | [Topic Overwrite](https://huggingface.co/datasets/helehan/topic-overwrite) |
| POPE | `dataset/pope` | [POPE](https://github.com/RUCAIBox/POPE) |
| MMHal-Bench | `dataset/mmhal` | [MMHal-Bench](https://drive.google.com/file/d/1mQyAbeGgRyiVV6qjVkUI1uY_g9E-bDTH/view?usp=sharing) |
| HallusionBench | `dataset/hallusion_bench` | [HallusionBench](https://github.com/tianyi-lab/HallusionBench) |
| AMBER | `dataset/amber` | [AMBER](https://github.com/junyangwang0410/AMBER) |

Update the paths in `script/preprocess/`, `script/train/`, and `script/eval/` if your local layout differs.

---

## Usage

### Preprocessing

Before training, compute reference-model log probabilities for the preference data. Configure `model_path`, `vision_tower`, `raw_data_path`, and `output_dir` in the corresponding script.

For LLaVA:

```bash
bash script/preprocess/run_preprocess.sh
```

For Muffin:

```bash
bash script/preprocess/run_preprocess_muffin.sh
```

### Training

Set `exp_name`, `ckpt`, and `raw_data_path` in the selected training script, then launch one of the following:

```bash
# LLaVA-v1.5-7B
bash script/train/train_7b.sh

# LLaVA-v1.5-13B
bash script/train/train_13b.sh

# Muffin-13B
bash script/train/muffin_train_main.sh
```

The scripts provide default VGDPO hyperparameters. Update them directly in the selected script when needed. The provided configuration uses eight GPUs by default; adjust `--num_gpus`, batch sizes, gradient accumulation, and the DeepSpeed configuration for your hardware.

### Evaluation

The evaluation wrappers take the checkpoint directory as their first argument. Before running them, configure the dataset paths, GPU IDs, and API credentials near the top of each script.

#### POPE

1. Download the [COCO 2014 validation images](http://images.cocodataset.org/zips/val2014.zip) and the [POPE annotations](https://github.com/RUCAIBox/POPE).
2. Place the images in `dataset/pope/val2014` and the annotation files in `dataset/pope/coco_output`.
3. Run the evaluation:

```bash
# LLaVA
bash script/eval/eval_pope.sh <checkpoint_path>

# Muffin
bash script/eval/eval_pope_muffin.sh <checkpoint_path>
```

#### HallusionBench

1. Download the [questions and annotations](https://github.com/tianyi-lab/HallusionBench/blob/main/HallusionBench.json) and the [images](https://drive.google.com/file/d/1eeO1i0G9BSZTE1yd5XeFwmrbe1hwyf_0/view?usp=sharing).
2. Place the data under `dataset/hallusion_bench`.
3. Set `openai_key`, `gpu_id`, and `data_dir` in the selected script.
4. Run the evaluation:

```bash
# LLaVA
bash script/eval/eval_hallusion.sh <checkpoint_path>

# Muffin
bash script/eval/eval_hallusion_muffin.sh <checkpoint_path>
```

HallusionBench uses a GPT-based evaluator. If necessary, update the API endpoint or model configuration in `eval/hallusion_evaluation.py`.

#### MMHal-Bench

1. Download [MMHal-Bench](https://drive.google.com/file/d/1mQyAbeGgRyiVV6qjVkUI1uY_g9E-bDTH/view?usp=sharing).
2. Place `mmhal-bench_with_image.jsonl` and `mmhal-bench_answer_template.json` under `dataset/mmhal`.
3. Set `openai_key`, `gpu_id`, and `data_dir` in the selected script.
4. Run the evaluation:

```bash
# LLaVA
bash script/eval/eval_mmhal.sh <checkpoint_path>

# Muffin
bash script/eval/eval_mmhal_muffin.sh <checkpoint_path>
```

MMHal-Bench uses a GPT-based evaluator. If necessary, update the API endpoint or model configuration in:

- `eval/eval_gpt_mmhal.py`

#### AMBER

1. Download the official [AMBER repository and data](https://github.com/junyangwang0410/AMBER), including its images.
2. Place the data under `dataset/amber` and check that `dataset/amber/data/query/query_all_shuffled.json` exists.
3. Install the supplementary SpaCy model:

```bash
python -m spacy download en_core_web_lg
```

4. Run the evaluation:

```bash
# LLaVA
bash script/eval/eval_amber.sh <checkpoint_path>

# Muffin
bash script/eval/eval_amber_muffin.sh <checkpoint_path>
```

---

## Citation

If you find our work helpful, please consider citing:

```bibtex
@inproceedings{
  liu2026from,
  title={From Squeezing to Grounding: Visual Guided {DPO} for Multimodal Hallucination Mitigation},
  author={Wenqi Liu and Hongxin He and Yunxiao Wang and Xuemeng Song and Yupeng Hu and Yinwei Wei},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=DdP4SoPK7L}
}
```

---

## Acknowledgement

- [TPO](https://github.com/topic-overwrite/topic-level-overwrite) and [RLAIF-V](https://github.com/RLHF-V/RLAIF-V): this work builds on their preference-data and training implementations.
- [LLaVA](https://github.com/haotian-liu/LLaVA): the LLaVA training and model implementation is adapted from this project.
