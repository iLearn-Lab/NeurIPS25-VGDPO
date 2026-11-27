<div align="center">
<h2 align="center"> <b>From Squeezing to Grounding: Visual Guided DPO for Multimodal Hallucination Mitigation</b>
</h2>


<a target="_blank" href="https://github.com/Liuwq-bit">Wenqi&#160;Liu</a><sup>1</sup>,
<a target="_blank" href="https://github.com/hehongxin666">Hongxin&#160;He</a><sup>1</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=GUiPxp0AAAAJ">Yunxiao&#160;Wang</a><sup>1</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=29gP4okAAAAJ">Xuemeng&#160;Song</a><sup>2</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=1ubmm5YAAAAJ">Yupeng&#160;Hu</a><sup>1</sup>,
<a target="_blank" href="https://scholar.google.com/citations?user=im-bS2YAAAAJ">Yinwei&#160;Wei</a><sup>1</sup>,
<br>
<sup>1</sup>Shandong University&#160;&#160;&#160;
<sup>2</sup>Southern University of Science and Technology&#160;&#160;&#160;
<br />

<a href='https://openreview.net/pdf?id=DdP4SoPK7L'><img src='https://img.shields.io/badge/Paper-OpenReview-red'></a>
<a href=''><img src='https://img.shields.io/badge/Model-7B-yellow'></a>
<a href=''><img src='https://img.shields.io/badge/Model-13B-yellow'></a>
<a href=''><img src='https://img.shields.io/badge/Dataset-HF-blue'></a>

</div>

---


This repository contains training, preprocessing, and evaluation code for visual-guided DPO on top of two multimodal backbones:

- `LLaVA v1.5`
- `Muffin (BEiT3)`

The codebase supports:

- offline preprocessing of reference log-probabilities
- VG-DPO training with mosaic-based visual perturbations
- optional visual contrast loss
- probe-sample monitoring during training
- evaluation on POPE, MMHal, HallusionBench, and AMBER

## Project Layout

```text
.
├── eval/                    # evaluation and GPT-based review scripts
├── llava/                   # LLaVA model code
├── muffin/                  # Muffin model, training, data, and eval code
├── script/
│   ├── eval/                # runnable evaluation shell scripts
│   ├── preprocess/          # reference-logp preprocessing scripts
│   ├── train/               # training entry scripts
│   └── zero*.json           # DeepSpeed configs
├── utils/                   # dataset merge and utility helpers
└── requirements.txt
```

## Environment

### Python Dependencies

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

### Additional Assets

You also need local model checkpoints and tokenizer assets. The scripts assume paths such as:

- `./models/llava-v1.5-7b`: [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b)
- `./models/llava-v1.5-13b`: [liuhaotian/llava-v1.5-13b](https://huggingface.co/liuhaotian/llava-v1.5-13b)
- `./models/clip-vit-large-patch14-336`: [openai/clip-vit-large-patch14-336](https://huggingface.co/openai/clip-vit-large-patch14-336)
- `./models/Muffin-13B`: [Yirany/Muffin-13B](https://huggingface.co/Yirany/Muffin-13B)
- `./models/all-MiniLM-L6-v2`: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

For the hallucination-mask pipeline in `muffin/train/train_muffin.py`, you may also need the SpaCy English model:

```bash
python -m spacy download en_core_web_lg
```

## Training and Evaluation Datasets

We sample 6k training samples from [helehan/topic-overwrite](https://huggingface.co/datasets/helehan/topic-overwrite), and use the official versions of POPE, MMHal, HallusionBench, and AMBER for evaluation.

You can download the datasets to local folders:

- `dataset/topic-overwrite-6k`: [helehan/topic-overwrite](https://huggingface.co/datasets/helehan/topic-overwrite)
- `dataset/pope`: [POPE](https://github.com/RUCAIBox/POPE)
- `dataset/mmhal`: [MMHal](https://drive.google.com/file/d/1mQyAbeGgRyiVV6qjVkUI1uY_g9E-bDTH/view?usp=sharing)
- `dataset/hallusion_bench`: [HallusionBench](https://github.com/tianyi-lab/HallusionBench)
- `dataset/amber`: [AMBER](https://github.com/junyangwang0410/AMBER)

## Preprocessing

Before VG-DPO training, compute reference model log-probabilities.

### LLaVA Reference Logps

Edit [script/preprocess/run_preprocess.sh](script/preprocess/run_preprocess.sh) and set:

- `model_path`
- `vision_tower`
- `raw_data_path`
- `output_dir`

Then run:

```bash
bash script/preprocess/run_preprocess.sh
```

### Muffin Reference Logps

Edit [script/preprocess/run_preprocess_muffin.sh](script/preprocess/run_preprocess_muffin.sh) and set:

- `model_path`
- `vision_tower`
- `raw_data_path`
- `output_dir`

Then run:

```bash
bash script/preprocess/run_preprocess_muffin.sh
```

## Training

The repository provides three main shell entry points.

### 1. LLaVA-7B VG-DPO

Edit [script/train/train_7b.sh](script/train/train_7b.sh):

- `exp_name`
- `ckpt`
- `raw_data_path`

Then run:

```bash
bash script/train/train_7b.sh <vg_tau> <vg_alpha> <vg_lambda> <vg_mosaic_size> <vg_visual_contrast_weight> <halluc_threshold>
```

Example:

```bash
bash script/train/train_7b.sh 10.0 0.0 1.0 256 1.0 0.7
```

### 2. LLaVA-13B VG-DPO

Edit [script/train/train_13b.sh](script/train/train_13b.sh):

- `exp_name`
- `ckpt`
- `raw_data_path`

Then run:

```bash
bash script/train/train_13b.sh <vg_tau> <vg_alpha> <vg_lambda> <vg_mosaic_size> <vg_visual_contrast_weight> <halluc_threshold>
```

### 3. Muffin VG-DPO

Edit [script/train/muffin_train_main.sh](script/train/muffin_train_main.sh):

- `exp_name`
- `ckpt`
- `raw_data_path`

Then run:

```bash
bash script/train/muffin_train_main.sh <vg_tau> <vg_alpha> <vg_lambda> <vg_mosaic_size> <vg_visual_contrast_weight> <halluc_threshold>
```

## Evaluation

The repository includes benchmark wrappers for both LLaVA and Muffin checkpoints.

### LLaVA Evaluation

POPE:

```bash
bash script/eval/eval_pope.sh <checkpoint_path>
```

MMHal:

```bash
bash script/eval/eval_mmhal.sh <checkpoint_path>
```

HallusionBench:

```bash
bash script/eval/eval_hallusion.sh <checkpoint_path>
```

AMBER:

```bash
bash script/eval/eval_amber.sh <checkpoint_path>
```

### Muffin Evaluation

POPE:

```bash
bash script/eval/eval_pope_muffin.sh <checkpoint_path>
```

MMHal:

```bash
bash script/eval/eval_mmhal_muffin.sh <checkpoint_path>
```

HallusionBench:

```bash
bash script/eval/eval_hallusion_muffin.sh <checkpoint_path>
```

AMBER:

```bash
bash script/eval/eval_amber_muffin.sh <checkpoint_path>
```

## Notes on Evaluation APIs

Some evaluation scripts call GPT-based evaluators through the OpenAI Python SDK. Before using them, update the API-related fields in the corresponding shell or Python files:

- `openai_key` in `script/eval/eval_mmhal*.sh`
- `openai_key` in `script/eval/eval_hallusion*.sh`
- `base_url` comments in:
  - [eval/eval_gpt_mmhal.py](eval/eval_gpt_mmhal.py)
  - [eval/eval_gpt_obj_halbench.py](eval/eval_gpt_obj_halbench.py)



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

- [TPO](https://github.com/topic-overwrite/topic-level-overwrite) and [RLAIF-V](https://github.com/RLHF-V/RLAIF-V): This work extends the implementations provided by these projects.
- [LLaVA](https://github.com/haotian-liu/LLaVA): The training process was carried out on the LLaVA model.