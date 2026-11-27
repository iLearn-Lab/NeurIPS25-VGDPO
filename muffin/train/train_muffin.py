# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import torch
import logging
import pathlib
import getpass
import transformers

from typing import Dict, Optional, Sequence, List
from dataclasses import dataclass, field
from torch.utils.data import Dataset

from utils.utils import is_main_process, get_rank
from utils.diff_lib import get_diff_ids, color_print_diff_pair, split_into_words
from muffin.eval.muffin_inference_logp import preference_collator_fn, concate_pad

# ================= [Added] Import NLP and semantic models =================
import spacy
from sentence_transformers import SentenceTransformer, util

print("\n[VG-DPO] Preloading SpaCy and Sentence-BERT globally (CPU mode to avoid CUDA fork conflicts)...", flush=True)
global_nlp = spacy.load("en_core_web_lg")
global_sbert = SentenceTransformer("./models/all-MiniLM-L6-v2", device='cpu')
global_fast_tok = None
print("[VG-DPO] NLP models preloaded.", flush=True)


def extract_noun_chunks(nlp_model, text):
    doc = nlp_model(text)
    chunks = []
    meta_and_abstract_lemmas = {
        "image", "picture", "photo", "scene", "background", "foreground",
        "number", "amount", "information", "presence", "setting", "environment",
        "this", "that", "it"
    }
    for chunk in doc.noun_chunks:
        if chunk.root.pos_ == "PRON": continue
        if chunk.root.lemma_.lower() in meta_and_abstract_lemmas: continue
        if len(chunk.text.strip()) <= 2: continue
        chunks.append({"text": chunk.text, "start": chunk.start_char, "end": chunk.end_char})
    return chunks

def find_hallucinated_spans(nlp_model, sbert_model, yw_text, yl_text, threshold=0.70):
    yw_chunks = extract_noun_chunks(nlp_model, yw_text)
    yl_chunks = extract_noun_chunks(nlp_model, yl_text)

    if not yl_chunks: return []
    if not yw_chunks: return [(c["start"], c["end"]) for c in yl_chunks]

    emb_w = sbert_model.encode([c["text"] for c in yw_chunks], convert_to_tensor=True)
    emb_l = sbert_model.encode([c["text"] for c in yl_chunks], convert_to_tensor=True)

    cosine_scores = util.cos_sim(emb_l, emb_w)
    max_scores, _ = torch.max(cosine_scores, dim=1)

    hallucinations = []
    for i, score in enumerate(max_scores):
        if score.item() < threshold:
            hallucinations.append((yl_chunks[i]["start"], yl_chunks[i]["end"]))
    return hallucinations
# ==========================================================



DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "</s>"
DEFAULT_UNK_TOKEN = "<unk>"

@dataclass
class DataCollatorForDPODataset(object):
    tokenizer: transformers.PreTrainedTokenizer
    beta: float
    mod_token_weight: float
    halluc_threshold: float

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        batch = preference_collator_fn(instances, self.tokenizer.pad_token_id)

        rej_instances, win_instances = list(zip(*instances))

        batch['beta'] = self.beta
        batch['ref_win_logp'] = torch.as_tensor(
            [x['ref_win_logp'] for x in win_instances])
        batch['ref_rej_logp'] = torch.as_tensor(
            [x['ref_rej_logp'] for x in rej_instances])
        batch['ref_win_avg_logp'] = torch.as_tensor(
            [x['ref_win_avg_logp'] for x in win_instances])
        batch['ref_rej_avg_logp'] = torch.as_tensor(
            [x['ref_rej_avg_logp'] for x in rej_instances])

        ref_win_per_token_logp = [torch.as_tensor(
            x['ref_win_per_token_logp']) for x in win_instances]
        ref_rej_per_token_logp = [torch.as_tensor(
            x['ref_rej_per_token_logp']) for x in rej_instances]

        batch['ref_win_per_token_logp'] = torch.nn.utils.rnn.pad_sequence(
            ref_win_per_token_logp, batch_first=True, padding_value=0)
        batch['ref_rej_per_token_logp'] = torch.nn.utils.rnn.pad_sequence(
            ref_rej_per_token_logp, batch_first=True, padding_value=0)

        win_input_ids = batch['win_input_ids']
        rej_input_ids = batch['rej_input_ids']
        win_labels = batch['win_labels']
        rej_labels = batch['rej_labels']
        assert batch['ref_win_per_token_logp'].size(1) >= win_input_ids.size(
            1) - 1, f"{batch['ref_win_per_token_logp'].size(1)} >= {win_input_ids.size(1) - 1}"
        assert batch['ref_rej_per_token_logp'].size(1) >= rej_input_ids.size(
            1) - 1, f"{batch['ref_rej_per_token_logp'].size(1)} >= {rej_input_ids.size(1) - 1}"

        # length of logp is one-token shorter since the last token's output is not used
        batch['ref_win_per_token_logp'] = batch['ref_win_per_token_logp'][:,
                                                                          :win_input_ids.size(1) - 1]
        batch['ref_rej_per_token_logp'] = batch['ref_rej_per_token_logp'][:,
                                                                          :rej_input_ids.size(1) - 1]

        # ================= [Added] Handle mosaic reference logps =================
        # Check whether mosaic reference logps exist (new data format)
        if 'ref_win_mosaic_per_token_logp' in win_instances[0] and win_instances[0]['ref_win_mosaic_per_token_logp'] is not None:
            ref_win_mosaic_per_token_logp = [torch.as_tensor(
                x['ref_win_mosaic_per_token_logp']) for x in win_instances]
            batch['ref_win_mosaic_per_token_logp'] = torch.nn.utils.rnn.pad_sequence(
                ref_win_mosaic_per_token_logp, batch_first=True, padding_value=0)
            batch['ref_win_mosaic_per_token_logp'] = batch['ref_win_mosaic_per_token_logp'][:,
                                                                              :win_input_ids.size(1) - 1]
        else:
            # Legacy data format: no mosaic reference logps, set to None
            batch['ref_win_mosaic_per_token_logp'] = None

        # Check whether rejected-sample mosaic reference logps exist (8-field format)
        if 'ref_rej_mosaic_per_token_logp' in rej_instances[0] and rej_instances[0]['ref_rej_mosaic_per_token_logp'] is not None:
            ref_rej_mosaic_per_token_logp = [torch.as_tensor(
                x['ref_rej_mosaic_per_token_logp']) for x in rej_instances]
            batch['ref_rej_mosaic_per_token_logp'] = torch.nn.utils.rnn.pad_sequence(
                ref_rej_mosaic_per_token_logp, batch_first=True, padding_value=0)
            batch['ref_rej_mosaic_per_token_logp'] = batch['ref_rej_mosaic_per_token_logp'][:,
                                                                              :rej_input_ids.size(1) - 1]
        else:
            batch['ref_rej_mosaic_per_token_logp'] = None
        # ================================================================

        win_token_weight = torch.ones_like(batch['ref_win_per_token_logp'])
        rej_token_weight = torch.ones_like(batch['ref_rej_per_token_logp'])


        # ================= [Added] Initialize NLP models and the global hallucination mask =================
        if getattr(self, "fast_tokenizer", None) is None:
            from transformers import AutoTokenizer
            try:
                # Use the same tokenizer as training instead of hardcoding `llava`
                self.fast_tokenizer = AutoTokenizer.from_pretrained(
                    self.tokenizer.name_or_path, use_fast=True, local_files_only=True)
            except Exception as e:
                print(f"[VG-DPO] Error loading fast_tokenizer: {e}; falling back to self.tokenizer", flush=True)
                self.fast_tokenizer = self.tokenizer
        rej_hallucination_mask = torch.zeros_like(batch['ref_rej_per_token_logp'])
        # ====================================================================



        for idx, (w, r, wl, rl, wlogp, rlogp) in enumerate(zip(win_input_ids, rej_input_ids, win_labels, rej_labels, ref_win_per_token_logp, ref_rej_per_token_logp)):
            valid_w = w[1:]
            valid_r = r[1:]
            min_match_size = 3
            r_mod, w_mod = get_diff_ids(
                valid_r.tolist(), valid_w.tolist(), min_match_size=min_match_size)
            r_mod_tokens = valid_r[r_mod]
            w_mod_tokens = valid_w[w_mod]
            win_token_weight[idx][w_mod] = self.mod_token_weight
            rej_token_weight[idx][r_mod] = self.mod_token_weight
            

            # ================= [Added] Compute the SBERT hallucination mask online =================
            # 1. Decode the preferred and rejected plain text
            #    (response tokens only: tokens where labels != -100)
            wl_shifted = wl[1:]  # Align labels with `valid_w`
            rl_shifted = rl[1:]
            w_response_mask = (wl_shifted != -100)
            r_response_mask = (rl_shifted != -100)
            w_response_ids = valid_w[w_response_mask]
            r_response_ids = valid_r[r_response_mask]
            yw_text = self.tokenizer.decode(w_response_ids[w_response_ids >= 0], skip_special_tokens=True)
            yl_text = self.tokenizer.decode(r_response_ids[r_response_ids >= 0], skip_special_tokens=True)

            # 2. Extract hallucinated spans
            hallucinated_spans = find_hallucinated_spans(global_nlp, global_sbert, yw_text, yl_text, threshold=self.halluc_threshold)

            # 3. Align tokens and mark hallucinated positions with 1.0
            #    (response tokens only)
            if hallucinated_spans:
                yl_encoded = self.fast_tokenizer(yl_text, add_special_tokens=False, return_offsets_mapping=True)
                offsets = yl_encoded.offset_mapping

                # `r_response_indices`: original positions of response tokens inside `valid_r`
                r_response_indices = torch.where(r_response_mask)[0]
                min_len = min(len(r_response_indices), len(offsets))
                for t_idx in range(min_len):
                    off = offsets[t_idx]
                    if off[0] == off[1]: continue
                    is_in_halluc_span = any(off[0] < h_end and off[1] > h_start for h_start, h_end in hallucinated_spans)
                    if is_in_halluc_span:
                        orig_idx = r_response_indices[t_idx].item()
                        if orig_idx < rej_hallucination_mask.shape[1]:
                            rej_hallucination_mask[idx][orig_idx] = 1.0
            # =================================================================

        batch['win_token_weight'] = win_token_weight
        batch['rej_token_weight'] = rej_token_weight
        batch['concatenated_token_weight'] = concate_pad(
            win_token_weight, rej_token_weight, 0)

        # [Added] Attach the mask to the batch
        batch['rej_hallucination_mask'] = rej_hallucination_mask

        for ins in win_instances:
            assert len(ins['input_ids']) == len(ins['labels'])
        for ins in rej_instances:
            assert len(ins['input_ids']) == len(ins['labels'])
        if torch.any(torch.isnan(batch['win_token_weight'])):
            print(f'win_token_weight fail', flush=True)
            exit()
        if torch.any(torch.isnan(batch['rej_token_weight'])):
            print(f'rej_token_weight fail', flush=True)
            exit()
        return batch


@dataclass
class LightweightProbeCollator(object):
    """Lightweight collator for probe evaluation. Only handles input_ids/labels/images and does not require reference logp."""
    tokenizer: transformers.PreTrainedTokenizer
    beta: float = 0.1
    mod_token_weight: float = 1.0

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        batch = preference_collator_fn(instances, self.tokenizer.pad_token_id)
        return batch
