#!/usr/bin/env python
"""
Muffin (BEiT3) data preprocessing script for computing reference model logps
(including mosaic reference logps).

Usage:
    deepspeed --num_gpus 8 script/preprocess/compute_ref_logps_muffin.py \
        --model_name_or_path /path/to/muffin-sft \
        --vision_tower beit3_large_patch16_448 \
        --raw_data_path /path/to/raw/dataset \
        --output_dir /path/to/output \
        --mosaic_size 256
"""

import os
import sys
import torch
import timm
import transformers
import datasets as hf_datasets
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from muffin.model.muffin import Beit3LlavaLlamaForCausalLM, interpolate_beit3
from muffin.model.utils import build_transform
from muffin.eval.muffin_inference_logp import inference_logp
import muffin.conversation as conversation_lib

DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"


@dataclass
class PreprocessArgs:
    model_name_or_path: str = field(metadata={"help": "Path to the Muffin SFT model"})
    raw_data_path: str = field(metadata={"help": "Path to the raw dataset (Hugging Face dataset format)"})
    output_dir: str = field(metadata={"help": "Output parquet directory"})
    vision_tower: str = field(default="beit3_large_patch16_448", metadata={"help": "BEiT3 model name"})
    model_max_length: int = field(default=2048)
    num_query: int = field(default=64, metadata={"help": "Number of learnable query tokens in BEiT3"})
    mm_use_im_start_end: bool = field(default=True)
    mosaic_size: int = field(default=256)
    bf16: bool = field(default=True)
    cache_dir: Optional[str] = field(default=None)
    local_rank: int = field(default=-1)


def main():
    parser = transformers.HfArgumentParser(PreprocessArgs)
    args = parser.parse_args_into_dataclasses()[0]

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl')

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    if args.local_rank >= 0:
        torch.cuda.set_device(args.local_rank)

    if rank == 0:
        print("=" * 80)
        print("Muffin (BEiT3) data preprocessing: compute reference model logps")
        print("=" * 80)
        print(f"Model path: {args.model_name_or_path}")
        print(f"Vision tower: {args.vision_tower}")
        print(f"Raw data path: {args.raw_data_path}")
        print(f"Output directory: {args.output_dir}")
        print(f"Mosaic size: {args.mosaic_size}")
        print(f"num_query: {args.num_query}")
        print(f"Distributed: {world_size} GPUs")
        print("=" * 80)

    # 1. Load the tokenizer
    if rank == 0:
        print("\n[1/7] Loading tokenizer...")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    # 2. Set the conversation template
    if rank == 0:
        print("[2/7] Setting conversation template (vicuna_v1)...")
    conversation_lib.default_conversation = conversation_lib.conv_templates["default"]

    # 3. Load the Muffin model
    if rank == 0:
        print("[3/7] Loading Muffin (BEiT3) model...")

    # Temporarily disable ZeRO-3 init during from_pretrained to avoid
    # parameter partitioning conflicts with torchscale's MultiwayNetwork.
    import transformers.integrations.deepspeed as _ds_integ
    _orig_ref = _ds_integ._hf_deepspeed_config_weak_ref
    _orig_obj = _orig_ref() if _orig_ref is not None else None
    _ds_integ.unset_hf_deepspeed_config()

    model = Beit3LlavaLlamaForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        torch_dtype=torch.float16,
    )

    if _orig_obj is not None:
        _ds_integ.set_hf_deepspeed_config(_orig_obj)
    model.config.use_cache = False

    # Handle vision tower interpolation
    if (hasattr(model.config, "mm_vision_tower") and
        args.vision_tower != model.config.mm_vision_tower):
        if rank == 0:
            print(f"    Vision tower interpolation: {model.config.mm_vision_tower} -> {args.vision_tower}")
        model.config.mm_vision_tower = args.vision_tower
        state_dict = interpolate_beit3(model.model.vision_tower, args.vision_tower)
        new_vision_tower = timm.create_model(args.vision_tower)
        new_vision_tower.load_state_dict(state_dict)
        model.model.vision_tower = new_vision_tower

    # 4. Initialize vision modules
    if rank == 0:
        print("[4/7] Initializing vision modules...")
    model_vision_dict = model.model.initialize_vision_modules(
        vision_tower=args.vision_tower,
        no_randaug=True,
        num_query=args.num_query,
    )
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model.model.vision_tower.to(dtype=dtype, device='cuda')

    # Initialize vision tokenizer
    tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))
    if args.mm_use_im_start_end:
        num_new = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))
        model.model.vision_config.use_im_start_end = True
        model.model.vision_config.im_start_token, model.model.vision_config.im_end_token = \
            tokenizer.convert_tokens_to_ids([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN])
    model.model.vision_config.im_patch_token = tokenizer.convert_tokens_to_ids([DEFAULT_IMAGE_PATCH_TOKEN])[0]

    # Remove unused BEiT3 components
    model.model.vision_tower.beit3.vision_embed.mask_token = None
    model.model.vision_tower.beit3.text_embed = None

    # Image processor
    _, eval_img_transform = model_vision_dict['image_processor']
    image_processor = eval_img_transform
    image_token_len = model_vision_dict['image_token_len']

    # 5. Switch the model to evaluation mode
    if rank == 0:
        print("[5/7] Switching model to evaluation mode...")
    model = model.cuda()
    model.eval()
    model.requires_grad_(False)

    # 6. Load the raw dataset
    if rank == 0:
        print(f"[6/7] Loading raw data: {args.raw_data_path}")
    hf_data = hf_datasets.load_dataset(args.raw_data_path)['train'].cast_column(
        "image", hf_datasets.Image(decode=False)
    )
    if rank == 0:
        print(f"    Dataset size: {len(hf_data)} samples")

    # 7. Run inference and save parquet outputs
    if rank == 0:
        print(f"[7/7] Running inference and saving to: {args.output_dir}")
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
        is_llava15=False,  # Muffin: direct forward, no prepare_inputs_labels_for_multimodal
        mosaic_size=args.mosaic_size,
    )

    if rank == 0:
        print("\n" + "=" * 80)
        print("Preprocessing complete!")
        print(f"Output files: {args.output_dir}/*logp*.parquet")
        print("=" * 80)


if __name__ == "__main__":
    main()
