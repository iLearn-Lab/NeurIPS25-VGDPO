#!/usr/bin/env python
"""
Standalone data preprocessing script for computing reference model logps
(including mosaic reference logps).

Usage:
    deepspeed --num_gpus 2 script/preprocess/compute_ref_logps.py \
        --model_name_or_path /path/to/llava-v1.5-7b \
        --vision_tower /path/to/clip-vit-large-patch14-336 \
        --raw_data_path /path/to/raw/dataset \
        --output_dir /path/to/output \
        --mosaic_size 16
"""

import os
import sys
import argparse
import torch
import transformers
import datasets as hf_datasets
from dataclasses import dataclass, field
from typing import Optional

# Add the project root to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from llava.model import LlavaLlamaForCausalLM
from muffin.eval.muffin_inference_logp import inference_logp
import muffin.conversation as conversation_lib


@dataclass
class PreprocessArgs:
    """Preprocessing arguments."""
    model_name_or_path: str = field(
        metadata={"help": "Path to the LLaVA model"}
    )
    vision_tower: str = field(
        metadata={"help": "Path to the CLIP vision tower"}
    )
    raw_data_path: str = field(
        metadata={"help": "Path to the raw dataset (Hugging Face dataset format)"}
    )
    output_dir: str = field(
        metadata={"help": "Output parquet directory"}
    )
    model_max_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length"}
    )
    mm_projector_type: str = field(
        default="mlp2x_gelu",
        metadata={"help": "Multimodal projector type"}
    )
    mm_vision_select_layer: int = field(
        default=-2,
        metadata={"help": "Which vision tower layer to select"}
    )
    mm_use_im_start_end: bool = field(
        default=False,
        metadata={"help": "Whether to use <im_start>/<im_end> tokens"}
    )
    mm_use_im_patch_token: bool = field(
        default=False,
        metadata={"help": "Whether to use the <im_patch> token"}
    )
    image_aspect_ratio: str = field(
        default="pad",
        metadata={"help": "Image aspect ratio handling mode"}
    )
    mosaic_size: int = field(
        default=16,
        metadata={"help": "Mosaic size"}
    )
    bf16: bool = field(
        default=True,
        metadata={"help": "Whether to use bfloat16"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Model cache directory"}
    )
    local_rank: int = field(
        default=-1,
        metadata={"help": "DeepSpeed local rank"}
    )


def main():
    # Parse arguments
    parser = transformers.HfArgumentParser(PreprocessArgs)
    args = parser.parse_args_into_dataclasses()[0]

    # Initialize the distributed environment (DeepSpeed will auto-init if needed)
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl')

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    # Bind each rank to its corresponding GPU (data parallelism)
    if args.local_rank >= 0:
        torch.cuda.set_device(args.local_rank)

    if rank == 0:
        print("=" * 80)
        print("Standalone data preprocessing script: compute reference model logps")
        print("=" * 80)
        print(f"Model path: {args.model_name_or_path}")
        print(f"Vision tower path: {args.vision_tower}")
        print(f"Raw data path: {args.raw_data_path}")
        print(f"Output directory: {args.output_dir}")
        print(f"Mosaic size: {args.mosaic_size}")
        print(f"Distributed: {world_size} GPUs")
        print("=" * 80)

    # 1. Load the tokenizer
    if rank == 0:
        print("\n[1/8] Loading tokenizer...")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
        truncation_side='right',
    )
    tokenizer.pad_token = tokenizer.unk_token

    # 2. Set the conversation template
    if rank == 0:
        print("[2/8] Setting conversation template...")
    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]

    # 3. Load the LLaVA model
    if rank == 0:
        print("[3/8] Loading LLaVA model...")
    model = LlavaLlamaForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        torch_dtype=(torch.bfloat16 if args.bf16 else None)
    )
    model.config.use_cache = False

    # 4. Initialize vision modules
    if rank == 0:
        print("[4/8] Initializing vision modules...")

    # Create a minimal `model_args` object for initialization
    @dataclass
    class SimpleModelArgs:
        vision_tower: str = args.vision_tower
        mm_vision_select_layer: int = args.mm_vision_select_layer
        pretrain_mm_mlp_adapter: Optional[str] = None
        mm_projector_type: str = args.mm_projector_type
        mm_use_im_start_end: bool = args.mm_use_im_start_end
        mm_use_im_patch_token: bool = args.mm_use_im_patch_token
        mm_patch_merge_type: str = "flat"
        mm_vision_select_feature: str = "patch"

    model_args = SimpleModelArgs()

    model.get_model().initialize_vision_modules(
        model_args=model_args,
        fsdp=None
    )

    vision_tower = model.get_vision_tower()
    vision_tower.to(
        dtype=torch.bfloat16 if args.bf16 else torch.float16,
        device='cuda'
    )

    # 5. Initialize the vision tokenizer and get the image processor
    if rank == 0:
        print("[5/8] Initializing vision tokenizer...")
    model.config.image_aspect_ratio = args.image_aspect_ratio
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.config.mm_use_im_start_end = args.mm_use_im_start_end
    model.config.mm_use_im_patch_token = args.mm_use_im_patch_token
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    # Get the image processor and image token length
    image_processor = lambda x: vision_tower.image_processor(x)['pixel_values'][0]
    image_token_len = model.get_vision_tower().num_patches

    # 6. Switch the model to evaluation mode
    if rank == 0:
        print("[6/8] Switching model to evaluation mode...")
    model = model.cuda()
    model.eval()
    model.requires_grad_(False)

    # 7. Load the raw dataset
    if rank == 0:
        print(f"[7/8] Loading raw data: {args.raw_data_path}")
    hf_data = hf_datasets.load_dataset(args.raw_data_path)['train'].cast_column(
        "image", hf_datasets.Image(decode=False)
    )

    if rank == 0:
        print(f"    Dataset size: {len(hf_data)} samples")

    # 8. Run inference and save parquet outputs
    if rank == 0:
        print(f"[8/8] Running inference and saving to: {args.output_dir}")
        os.makedirs(args.output_dir, exist_ok=True)

    torch.distributed.barrier()

    inference_logp(
        model=model,
        tokenizer=tokenizer,
        hf_data=hf_data,
        cache_file=args.output_dir,
        image_token_len=image_token_len,
        img_processor=image_processor,
        use_im_start_end=args.mm_use_im_start_end,
        is_llava15=True,
        mosaic_size=args.mosaic_size
    )

    if rank == 0:
        print("\n" + "=" * 80)
        print("Preprocessing complete!")
        print(f"Output files: {args.output_dir}/TPO-Dataset-withlogp_*.parquet")
        print("=" * 80)


if __name__ == "__main__":
    main()
