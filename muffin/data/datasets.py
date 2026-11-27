import io
import gc
import os
import json
import random
import numpy
import torch
import base64
import pandas as pd
import os.path as op
import torch.utils.data as torch_data
import glob

from PIL import Image
from typing import List, Iterator
from muffin.data.tsv_file import TSVFile
from torch.utils.data.sampler import Sampler
from muffin.eval.muffin_inference_logp import inference_logp
import datasets as hf_datasets

def bytes_to_PIL_image(img_buffer):
    img_io = io.BytesIO(img_buffer)
    img_io.seek(0)
    image = Image.open(img_io).convert('RGB')
    return image

class TPODataset(torch_data.Dataset):
    def __init__(self, data_dir: str, reference_model=None,
                 tokenizer=None, image_token_len=None, img_processor=None, use_im_start_end=True, is_llava15=False, raw_data_path=None, mosaic_size=16):
        super().__init__()

        if not op.exists(data_dir):
            os.makedirs(data_dir, exist_ok=True)

        data_path = [file for file in os.listdir(data_dir) if file.endswith('.parquet') and 'logp' in file]
        self.data_path = data_dir

        if len(data_path) == 0:
            assert reference_model is not None, "`reference_model` is mandatory when logps do not exist."
            assert raw_data_path is not None
            if not op.exists(raw_data_path):
                os.mkdir(raw_data_path)
            hf_data = hf_datasets.load_dataset(raw_data_path)['train'].cast_column("image", hf_datasets.Image(decode=False))

            inference_logp(reference_model, tokenizer, hf_data, self.data_path,
                            image_token_len, img_processor, use_im_start_end, is_llava15=is_llava15, mosaic_size=mosaic_size)

            torch.distributed.barrier()

            parquet_files = glob.glob(os.path.join(data_dir, "*logp*.parquet"))
            self.data = hf_datasets.load_dataset("parquet", data_files={'train': parquet_files})['train'].cast_column("image", hf_datasets.Image(decode=False))
        else:
            # 1. Only look for files containing `logp` to avoid interference from old files
            parquet_files = glob.glob(os.path.join(data_dir, "*logp*.parquet"))

            # 2. If nothing is found, print a warning (optional)
            if not parquet_files:
                print(f"Warning: No *logp*.parquet files found in {data_dir}, falling back to all parquet files.")
                parquet_files = glob.glob(os.path.join(data_dir, "*.parquet"))

            # 3. Force the `parquet` engine to read physical files directly and ignore bad cache entries
            self.data = hf_datasets.load_dataset("parquet", data_files={'train': parquet_files})['train'].cast_column("image", hf_datasets.Image(decode=False))


            #self.data = hf_datasets.load_dataset(data_dir)['train'].cast_column("image", hf_datasets.Image(decode=False))
        self.line_idx = list(range(len(self.data)))
        random.shuffle(self.line_idx)

    def __len__(self):
        return len(self.data)
    

    def __getitem__(self, index):
        sample = self.data[self.line_idx[index]]
        question = {'from': 'human', 'value': f"<image>\n{sample['question']}"}
        chosen = {'from': 'gpt', 'value': sample['chosen']}
        rejected = {'from': 'gpt', 'value': sample['rejected']}

        image = bytes_to_PIL_image(sample['image']['bytes'])

        metainfo = {
            "origin_dataset": sample['origin_dataset'],
            "origin_split": sample['origin_split'],
            "origin_idx": sample['idx'],
            "image_id": sample['image_path'],
        }

        data_dict = {
            'image': image,
            "question": question,
            "chosen": chosen,
            "rejected": rejected,
            "idx": sample['idx'],
            "metainfo": metainfo
        }
        logps = json.loads(sample['logps'])

        if type(logps) == type([]):
            # Latest format: 8 fields (including `win_mosaic` + `rej_mosaic` per-token logp)
            if len(logps) == 8:
                (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
                data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp'],
                data_dict['ref_win_mosaic_per_token_logp'], data_dict['ref_rej_mosaic_per_token_logp']) = logps
            # 7 fields (`win_mosaic` only)
            elif len(logps) == 7:
                (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
                data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp'],
                data_dict['ref_win_mosaic_per_token_logp']) = logps
                data_dict['ref_rej_mosaic_per_token_logp'] = None
            # Legacy format: 6 fields (for backward compatibility)
            else:
                (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
                data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp']) = logps
                data_dict['ref_win_mosaic_per_token_logp'] = None
                data_dict['ref_rej_mosaic_per_token_logp'] = None
        else:
            logps_list = logps['logps']
            if len(logps_list) == 8:
                (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
                data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp'],
                data_dict['ref_win_mosaic_per_token_logp'], data_dict['ref_rej_mosaic_per_token_logp']) = logps_list
            elif len(logps_list) == 7:
                (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
                data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp'],
                data_dict['ref_win_mosaic_per_token_logp']) = logps_list
                data_dict['ref_rej_mosaic_per_token_logp'] = None
            else:
                (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
                data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp']) = logps_list
                data_dict['ref_win_mosaic_per_token_logp'] = None
                data_dict['ref_rej_mosaic_per_token_logp'] = None

        return data_dict


    # def __getitem__(self, index):
    #     sample = self.data[self.line_idx[index]]
    #     question = {'from': 'human', 'value': f"<image>\n{sample['question']}"}
    #     chosen = {'from': 'gpt', 'value': sample['chosen']}
    #     rejected = {'from': 'gpt', 'value': sample['rejected']}

    #     image = bytes_to_PIL_image(sample['image']['bytes'])

    #     metainfo = {
    #         "origin_dataset": sample['origin_dataset'],
    #         "origin_split": sample['origin_split'],
    #         "origin_idx": sample['idx'],
    #         "image_id": sample['image_path'],
    #     }

    #     data_dict = {
    #         'image': image,
    #         "question": question,
    #         "chosen": chosen,
    #         "rejected": rejected,
    #         "idx": sample['idx'],
    #         "metainfo": metainfo
    #     }
    #     logps=json.loads(sample['logps'])

    #     if type(logps) == type([]):
    #         (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
    #         data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp']) = logps
    #     else:
    #         (data_dict['ref_win_logp'], data_dict['ref_win_avg_logp'], data_dict['ref_win_per_token_logp'],
    #         data_dict['ref_rej_logp'], data_dict['ref_rej_avg_logp'], data_dict['ref_rej_per_token_logp']) = logps['logps']

    #     return data_dict


class ChunckedRandomSampler(Sampler[int]):
    def __init__(self, data_source, chunk_size=5000) -> None:
        self.data_source = data_source
        self.chunk_size = chunk_size

    def __iter__(self):
        n = len(self.data_source)
        seed = int(torch.empty((), dtype=torch.int64).random_().item())
        print(f'Chuncked Random Sampler seed is {seed}')
        generator = torch.Generator()
        generator.manual_seed(seed)

        for st in torch.randperm(n // self.chunk_size, generator=generator).tolist():
            base = st * self.chunk_size
            for i in torch.randperm(self.chunk_size, generator=generator).tolist():
                yield base + i

        base = (n // self.chunk_size) * self.chunk_size
        for i in torch.randperm(n % self.chunk_size, generator=generator).tolist():
            yield base + i

    def __len__(self) -> int:
        return len(self.data_source)
