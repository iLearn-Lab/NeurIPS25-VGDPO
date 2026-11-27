"""
Muffin (BEiT3) VG-DPO Training Entry Point.
Independent from train_llava15.py, but reuses VG-DPO loss, TPODataset, and DataCollator.
"""
import os
import sys
import gc
import torch
import random
import logging
import copy
import pathlib
import getpass
import timm
import transformers
from typing import Dict, Optional, Sequence, List
from dataclasses import dataclass, field
from torch.utils.data import Dataset
from functools import partial

from muffin.train.args import ModelArguments, DataArguments, TrainingArguments
from utils.utils import is_main_process, get_rank
from muffin.train.trainers import MuffinVGDPOTrainer, ProbeMonitorCallback
from muffin.data.datasets import TPODataset
from muffin.train.train_utils import encode_multimodal_preference_sample, preprocess_v1
from muffin.train.train_muffin import DataCollatorForDPODataset, LightweightProbeCollator

from muffin.model.muffin import (
    Beit3LlavaLlamaForCausalLM, Beit3LlavaConfig,
    interpolate_beit3, construct_query_parameter,
)
from muffin.model.utils import build_transform, stop_gradient_by_name
import muffin.conversation as conversation_lib
import datasets as hf_datasets

DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "</s>"
DEFAULT_UNK_TOKEN = "<unk>"


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    # Restore use_cache before saving so eval can use KV cache
    model_to_save = trainer.model
    if hasattr(model_to_save, 'module'):
        model_to_save = model_to_save.module
    model_to_save.config.use_cache = True

    trainer.save_model(output_dir)
    if trainer.is_world_process_zero():
        print(f"Force saving config to {output_dir}")
        model_to_save.config.save_pretrained(output_dir)
        print(f"Force saving tokenizer to {output_dir}")
        trainer.tokenizer.save_pretrained(output_dir)

    # Set back for training
    model_to_save.config.use_cache = False


class MuffinDPODataset(Dataset):
    """DPO dataset wrapper for Muffin, reusing TPODataset."""
    def __init__(self, tokenizer, data_dir, multimodal_cfg,
                 reference_model=None, raw_data_path=None, mosaic_size=16):
        super().__init__()
        self.tokenizer = tokenizer
        self.list_data_dict = TPODataset(
            data_dir, reference_model, tokenizer,
            multimodal_cfg['image_token_len'],
            multimodal_cfg['image_processor'],
            multimodal_cfg['use_im_start_end'],
            is_llava15=False,  # Muffin uses im_start/im_end style
            raw_data_path=raw_data_path,
            mosaic_size=mosaic_size,
        )
        self.multimodal_cfg = multimodal_cfg
        self.multimodal_cfg['keep_image_tag'] = False  # Muffin needs <im_start><im_patch>*N<im_end> expansion

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        source: dict = self.list_data_dict[i]
        # preprocess_func=None → uses preprocess() (SINGLE template), matching CHiP/Muffin SFT
        rej_data_dict, win_data_dict = encode_multimodal_preference_sample(
            source, self.tokenizer, self.multimodal_cfg, preprocess_func=None)
        return rej_data_dict, win_data_dict


def make_dpo_data_module(tokenizer, data_args, reference_model, mosaic_size=16):
    train_dataset = MuffinDPODataset(
        tokenizer=tokenizer,
        data_dir=data_args.data_dir,
        multimodal_cfg=dict(
            is_multimodal=data_args.is_multimodal,
            image_token_len=data_args.image_token_len,
            image_folder=data_args.image_folder,
            image_aspect_ratio=data_args.image_aspect_ratio,
            use_im_start_end=getattr(data_args, 'mm_use_im_start_end', False),
            image_processor=getattr(data_args, 'image_processor', None),
            data_source_names=getattr(data_args, 'data_source_names'),
            data_source_weights=getattr(data_args, 'data_source_weights'),
            shuffle_data=data_args.shuffle_data,
        ),
        reference_model=reference_model,
        raw_data_path=data_args.raw_data_path,
        mosaic_size=mosaic_size,
    )
    print(f'[Muffin] Train data size is {len(train_dataset)}', flush=True)
    data_collator = DataCollatorForDPODataset(
        tokenizer=tokenizer, beta=data_args.dpo_beta,
        mod_token_weight=data_args.dpo_token_weight,
        halluc_threshold=data_args.halluc_threshold,
    )
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)


def make_probe_data_module(tokenizer, data_args, training_args):
    """Sample probe data from the raw dataset for policy-logp evaluation only, without requiring reference logp."""
    from muffin.eval.muffin_inference_logp import preference_collator_fn, SFT_collator_fn
    from muffin.data.datasets import bytes_to_PIL_image

    probe_data_path = training_args.probe_data_path
    probe_sample_size = training_args.probe_sample_size
    probe_output_dir = os.path.join(os.path.dirname(probe_data_path), 'topic-overwrite-probe-muffin')

    # Sample or reuse raw probe data
    probe_parquet = os.path.join(probe_output_dir, f'TPO-Dataset-probe-{probe_sample_size}.parquet')
    if os.path.exists(probe_parquet):
        if is_main_process():
            print(f"[Muffin ProbeMonitor] Reusing existing probe samples: {probe_parquet}", flush=True)
        hf_data = hf_datasets.load_dataset("parquet", data_files={'train': [probe_parquet]})['train']
        hf_data = hf_data.cast_column("image", hf_datasets.Image(decode=False))
    else:
        hf_data = hf_datasets.load_dataset(probe_data_path)['train'].cast_column(
            "image", hf_datasets.Image(decode=False))
        total_size = len(hf_data)
        probe_size = min(probe_sample_size, total_size)
        all_indices = list(range(total_size))
        random.shuffle(all_indices)
        probe_indices = sorted(all_indices[:probe_size])
        hf_data = hf_data.select(probe_indices)

        if is_main_process():
            print(f"[Muffin ProbeMonitor] Sampling {probe_size} probe examples for the first time", flush=True)
            os.makedirs(probe_output_dir, exist_ok=True)
            hf_data.to_pandas().to_parquet(probe_parquet)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Lightweight probe dataset: only tokenization + image processing, no reference logp
    class ProbeDataset(Dataset):
        def __init__(self, data, tokenizer, multimodal_cfg):
            self.data = data
            self.tokenizer = tokenizer
            self.multimodal_cfg = multimodal_cfg

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            sample = self.data[index]
            question = {'from': 'human', 'value': f"<image>\n{sample['question']}"}
            chosen = {'from': 'gpt', 'value': sample['chosen']}
            rejected = {'from': 'gpt', 'value': sample['rejected']}
            image = bytes_to_PIL_image(sample['image']['bytes'])

            source = {
                'image': image,
                'question': question,
                'chosen': chosen,
                'rejected': rejected,
            }
            rej_data_dict, win_data_dict = encode_multimodal_preference_sample(
                source, self.tokenizer, self.multimodal_cfg, preprocess_func=None)
            return rej_data_dict, win_data_dict

    probe_dataset = ProbeDataset(
        data=hf_data,
        tokenizer=tokenizer,
        multimodal_cfg=dict(
            is_multimodal=data_args.is_multimodal,
            image_token_len=data_args.image_token_len,
            image_folder=data_args.image_folder,
            image_aspect_ratio=data_args.image_aspect_ratio,
            use_im_start_end=getattr(data_args, 'mm_use_im_start_end', False),
            image_processor=getattr(data_args, 'image_processor', None),
            keep_image_tag=False,
        ),
    )

    probe_collator = LightweightProbeCollator(
        tokenizer=tokenizer, beta=data_args.dpo_beta, mod_token_weight=data_args.dpo_token_weight)

    if is_main_process():
        print(f"[Muffin ProbeMonitor] Probe dataset size: {len(probe_dataset)} (policy logp only, no ref logp)", flush=True)

    return probe_dataset, probe_collator


def init_model(model_args, data_args, training_args):
    # ==================== Load Muffin (BEiT3) Model ====================
    compute_dtype = torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else torch.float32)
    model = Beit3LlavaLlamaForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    # Handle vision tower interpolation if needed
    if (hasattr(model.config, "mm_vision_tower") and
        model_args.vision_tower is not None and
        model_args.vision_tower != model.config.mm_vision_tower):
        print(f'Update vision arch from {model.config.mm_vision_tower} to {model_args.vision_tower}', flush=True)
        model.config.mm_vision_tower = model_args.vision_tower
        state_dict = interpolate_beit3(model.model.vision_tower, model_args.vision_tower)
        new_vision_tower = timm.create_model(model_args.vision_tower)
        new_vision_tower.load_state_dict(state_dict)
        model.model.vision_tower = new_vision_tower

    if model_args.freeze_backbone:
        model.model.requires_grad_(False)

    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # ==================== Tokenizer ====================
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    # Muffin SFT uses 'default' (SINGLE sep) template, keep consistent for DPO
    conversation_lib.default_conversation = conversation_lib.conv_templates["default"]
    print(f"[Muffin] conv template: {conversation_lib.default_conversation}")

    # ==================== Initialize Vision Modules ====================
    if model_args.vision_tower is not None:
        model_vision_dict = model.model.initialize_vision_modules(
            vision_tower=model_args.vision_tower,
            no_randaug=training_args.no_randaug,
            num_query=model_args.num_query,
        )
        dtype = compute_dtype
        model.model.vision_tower.to(dtype=dtype, device=training_args.device)

        # Image processor: muffin uses build_transform
        train_img_transform, eval_img_transform = model_vision_dict['image_processor']
        data_args.image_processor = train_img_transform
        data_args.image_token_len = model_vision_dict['image_token_len']
        data_args.is_multimodal = True

        # Gradient control
        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            for p in model.model.mm_projector.parameters():
                p.requires_grad = True
            model.model.query.requires_grad_(True)
            beit3 = model.model.vision_tower.beit3
            beit3.requires_grad_(True)
            if training_args.deepspeed:
                beit3.vision_embed.requires_grad_(False)
                beit3.apply(stop_gradient_by_name('A'))

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.model.mm_projector.parameters():
                p.requires_grad = False

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        model.initialize_vision_tokenizer(
            mm_use_im_start_end=model_args.mm_use_im_start_end,
            tokenizer=tokenizer,
            device=training_args.device,
            tune_mm_mlp_adapter=model_args.tune_mm_mlp_adapter,
        )

        if model.config.fully_tune if hasattr(model.config, 'fully_tune') else training_args.fully_tune:
            model.requires_grad_(True)

        # Remove unused BEiT3 components to save memory
        model.model.vision_tower.beit3.vision_embed.mask_token = None
        model.model.vision_tower.beit3.text_embed = None

    params_no_grad = [n for n, p in model.named_parameters() if not p.requires_grad]
    if is_main_process():
        print(f'[Muffin] No grad params: {params_no_grad}', flush=True)

    # ==================== DPO Data ====================
    # Reference logp has already been computed during preprocessing and stored in parquet, so no reference model is needed here
    probe_data = None
    if training_args.task == 'DPO':
        data_module = make_dpo_data_module(
            tokenizer, data_args=data_args,
            reference_model=None,
            mosaic_size=getattr(training_args, 'vg_mosaic_size', 16),
        )

        # Probe samples (lightweight mode, policy logp only, no reference logp)
        if getattr(training_args, 'probe_monitor', False) and training_args.probe_data_path:
            probe_dataset, probe_collator = make_probe_data_module(
                tokenizer, data_args, training_args)
            probe_data = (probe_dataset, probe_collator)
    else:
        raise NotImplementedError(f"Task {training_args.task} not supported for Muffin")

    return model.cuda(), data_module, tokenizer, probe_data


def train():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}

    data_args.data_source_names = data_args.data_source_names.split('#')
    data_args.data_source_weights = [int(x) for x in data_args.data_source_weights.split('#')]
    data_args.eval_data_source_names = (
        data_args.eval_data_source_names.split('#')
        if data_args.eval_data_source_names is not None else None
    )
    data_args.kto_win_data_source_names = data_args.kto_win_data_source_names.split('#')
    data_args.kto_win_data_source_weights = list(map(int, data_args.kto_win_data_source_weights.split('#')))
    data_args.kto_rej_data_source_names = data_args.kto_rej_data_source_names.split('#')
    data_args.kto_rej_data_source_weights = list(map(int, data_args.kto_rej_data_source_weights.split('#')))

    model, data_module, tokenizer, probe_data = init_model(model_args, data_args, training_args)

    if training_args.task == 'DPO':
        trainer = MuffinVGDPOTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            **data_module,
        )
    else:
        raise NotImplementedError

    # Probe monitor
    if probe_data is not None:
        probe_dataset, probe_collator = probe_data
        probe_callback = ProbeMonitorCallback(
            probe_dataset=probe_dataset,
            data_collator=probe_collator,
            args=training_args,
            dpo_beta=data_args.dpo_beta,
            is_llava15=False,  # Muffin: direct forward, no prepare_inputs_labels_for_multimodal
        )
        trainer.add_callback(probe_callback)
        if is_main_process():
            print(f"[Muffin ProbeMonitor] Callback registered; evaluating every {training_args.probe_eval_steps} steps", flush=True)

    print(f'[Muffin] Training args: {training_args}')
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        print(f'[Muffin] Resume from checkpoint.')
        trainer.train(resume_from_checkpoint=True)
    else:
        print(f'[Muffin] Train from start.')
        trainer.train()
    trainer.save_state()
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
