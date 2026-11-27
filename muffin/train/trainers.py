from torch import nn
from torch.utils.data.sampler import Sampler, RandomSampler, SequentialSampler
import os
import math
import torch
import wandb
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

from transformers import Trainer
from transformers import TrainerCallback
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from torch import Tensor
from torch.nn import Module
from utils.utils import is_main_process
import copy

from muffin.eval.muffin_inference_logp import get_batch_logps, get_batch_logps_minicpm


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

class ZephyrTrainer(Trainer):
    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None:
            return None

        # Build the sampler.
        # return RandomSampler(self.train_dataset)
        return SequentialSampler(self.train_dataset)

        # if self.args.group_by_length:
        #     assert NotImplementedError
        # else:
        #     if len(self.train_dataset) >= 50_000_000:
        #         return ChunckedRandomSampler(self.train_dataset)
        #     else:
        #         # print(f'Data set size is :{len(self.train_dataset)}', flush=True)
        #         # return SequentialSampler(self.train_dataset)

        #         print(f'Shuffle Data set size is :{len(self.train_dataset)}', flush=True)
        #         return RandomSampler(self.train_dataset)

def forward_DPO(model, input_ids, labels, attention_mask, images, **kwargs):
    token_weighted = kwargs.pop('token_weighted', False)
    dpo_use_average = kwargs.pop('dpo_use_average', False)
    is_minicpm = kwargs.pop('is_minicpm', False)

    # Remove kwargs that `model.forward` does not accept
    kwargs.clear()

    output = model(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        images=images,
    )

    logits_f32 = output.logits.float()
    impl = get_batch_logps_minicpm if is_minicpm else get_batch_logps
    if token_weighted:
        token_log_prob = impl(
            logits_f32, labels, return_per_token_logp=True)
        return token_log_prob
    else:
        log_prob, average_log_prob = impl(
            logits_f32, labels, return_per_token_logp=False)
        if dpo_use_average:
            return average_log_prob
        return log_prob


def dpo_loss(policy_chosen_logps: torch.FloatTensor,
             policy_rejected_logps: torch.FloatTensor,
             reference_chosen_logps: torch.FloatTensor,
             reference_rejected_logps: torch.FloatTensor,
             beta: float,
             alpha: float = 0.0,
             reference_free: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
             
    # 1. Compute the log ratio (pi_theta / pi_ref)
    # log(a/b) = log(a) - log(b)
    chosen_log_ratios = policy_chosen_logps - reference_chosen_logps
    rejected_log_ratios = policy_rejected_logps - reference_rejected_logps

    # 2. Compute r_l_hat (your formula)
    # hat{r_l} = -log(pi_theta(y_l)) + log(pi_ref(y_l)) = - (policy - ref)
    r_l_hat = -rejected_log_ratios

    # 3. Compute eta (your formula)
    # eta = clip(exp(-alpha * r_l_hat), 0, 1)
    # Note: read alpha from self.args; default to 1.0 if it is undefined
    eta = torch.clamp(torch.exp(-alpha * r_l_hat), min=0.0, max=1.0)

    # 4. Compute the final logits (before sigmoid)
    # term1 = beta * log(pi_theta(w) / pi_ref(w))
    # term2 = eta * beta * log(pi_theta(l) / pi_ref(l))
    # Logits = term1 - term2
    logits = beta * chosen_log_ratios - eta * beta * rejected_log_ratios

    # 5. Compute the loss
    # L = -log(sigma(logits))
    losses = -torch.nn.functional.logsigmoid(logits)

    # # Anchor term
    # losses += -torch.nn.functional.logsigmoid(beta * chosen_log_ratios)

    # Return the loss and rewards for logging (keep the original logging logic unchanged)
    chosen_rewards = beta * chosen_log_ratios.detach()
    rejected_rewards = beta * rejected_log_ratios.detach()

    return losses, chosen_rewards, rejected_rewards,r_l_hat.detach(),eta.detach()

def vg_dpo_loss(
    policy_chosen_logps_per_token: torch.FloatTensor,
    policy_rejected_logps_per_token: torch.FloatTensor,
    policy_empty_chosen_logps_per_token: torch.FloatTensor,
    policy_empty_rejected_logps_per_token: torch.FloatTensor,
    reference_chosen_logps_per_token: torch.FloatTensor,
    reference_rejected_logps_per_token: torch.FloatTensor,
    beta_base: float,
    tau: float,
    alpha: float,
    lam: float,
    win_weighted_mask: torch.FloatTensor,
    rej_weighted_mask: torch.FloatTensor,
    rej_hallucination_mask: Optional[torch.FloatTensor] = None,
    ref_mosaic_chosen_logps_per_token: Optional[torch.FloatTensor] = None,
    ref_mosaic_rejected_logps_per_token: Optional[torch.FloatTensor] = None,
    training_progress: float = 1.0,
) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    VG-DPO Loss (Sequence-level beta):
    - Prefer D_t from the reference model (fixed); otherwise fall back to the policy model's D_t (dynamic)
    - Dynamic lambda: lam_eff = lam * training_progress, staying close to the original DPO early and easing compression later
    """
    # ================= 1. Compute the visual dependency score D_t (token level) =================
    if ref_mosaic_chosen_logps_per_token is not None:
        D_t_chosen = reference_chosen_logps_per_token - ref_mosaic_chosen_logps_per_token
        print("[Debug] D_t_chosen: using reference model (fixed)")
    else:
        D_t_chosen = policy_chosen_logps_per_token - policy_empty_chosen_logps_per_token
        print("[Debug] D_t_chosen: using policy model (dynamic)")

    if ref_mosaic_rejected_logps_per_token is not None:
        D_t_rejected = reference_rejected_logps_per_token - ref_mosaic_rejected_logps_per_token
        print("[Debug] D_t_rejected: using reference model (fixed)")
    else:
        D_t_rejected = policy_rejected_logps_per_token - policy_empty_rejected_logps_per_token
        print("[Debug] D_t_rejected: using policy model (dynamic)")

    # ================= 2. Compute the dynamic threshold delta (per sequence) =================
    def _compute_dynamic_delta(D_t, mask):
        """Compute mu_D and sigma_D independently for each sequence and return per-sequence delta."""
        valid_count = mask.sum(dim=-1, keepdim=True).clamp(min=1)  # (B, 1)
        mu_D = (D_t * mask).sum(dim=-1, keepdim=True) / valid_count  # (B, 1)
        sigma_D = torch.sqrt(((D_t - mu_D) ** 2 * mask).sum(dim=-1, keepdim=True) / valid_count)  # (B, 1)
        delta = mu_D + alpha * sigma_D  # (B, 1)
        return delta, mu_D

    delta_chosen, mu_D_chosen = _compute_dynamic_delta(D_t_chosen, win_weighted_mask)
    delta_rejected, mu_D_rejected = _compute_dynamic_delta(D_t_rejected, rej_weighted_mask)

    # ================= 3. Compute the token-level visual gate g_t =================
    g_t_chosen = torch.relu(torch.tanh((D_t_chosen - delta_chosen) / tau))      # (B, L)
    g_t_rejected = torch.relu(torch.tanh((D_t_rejected - delta_rejected) / tau)) # (B, L)

    # g_t_chosen = torch.relu((D_t_chosen - delta_chosen) / tau)      # (B, L)
    # g_t_rejected = torch.relu((D_t_rejected - delta_rejected) / tau) # (B, L)

    # ================= 4. Aggregate into sequence-level g_seq (weighted mean) =================
    # Positive samples: directly take the weighted mean of g_t over valid tokens
    g_seq_chosen = (g_t_chosen * win_weighted_mask).sum(dim=-1) / win_weighted_mask.sum(dim=-1).clamp(min=1)  # (B,)

    # Negative samples: combine with the hallucination mask and count only visually relevant incorrect tokens
    if rej_hallucination_mask is None:
        rej_hallucination_mask = torch.ones_like(D_t_rejected)
    # # rej_hallucination_mask: 1 = hallucinated, 0 = correct
    # # Only hallucinated tokens contribute g_t to the rejected visual score
    # g_t_rej_halluc = g_t_rejected * rej_hallucination_mask
    # g_seq_rejected = (g_t_rej_halluc * rej_weighted_mask).sum(dim=-1) / rej_weighted_mask.sum(dim=-1).clamp(min=1)  # (B,)

    # Visually relevant tokens: valid tokens with g_t > 0
    visual_token_mask = (g_t_rejected > 0).float() * rej_weighted_mask
    visual_token_count = visual_token_mask.sum(dim=-1).clamp(min=1)  # (B,)

    # Visual hallucination tokens: visually relevant and hallucinated
    visual_halluc_mask = visual_token_mask * rej_hallucination_mask
    visual_halluc_count = visual_halluc_mask.sum(dim=-1)  # (B,)

    # Hallucination ratio: visual hallucination token count / visually relevant token count
    halluc_ratio = visual_halluc_count / visual_token_count  # (B,), [0, 1]

    # ================= 5. Compute sequence-level beta =================
    # Dynamic lambda: lam_eff ≈ 0 early (close to original DPO), lam_eff -> lam later (eases compression)
    lam_eff = lam * training_progress
    beta_chosen = beta_base
    # beta_rejected = beta_base * (1.0 - lam_eff * halluc_ratio)   # (B,)  <= beta_base
    beta_rejected = beta_base * (1.0 + lam_eff * halluc_ratio)   # (B,)  <= beta_base
    beta_rejected = torch.clamp(beta_rejected, min=0.0)         # Safety lower bound

    print("[Debug] beta_chosen  (seq): {:.4f} (fixed)".format(beta_base))
    print("[Debug] beta_rejected(seq): mean {:.4f}, max {:.4f}, min {:.4f}".format(
        beta_rejected.mean().item(), beta_rejected.max().item(), beta_rejected.min().item()))
    print("[Debug] halluc_ratio      : mean {:.4f}, max {:.4f}, min {:.4f}".format(
        halluc_ratio.mean().item(), halluc_ratio.max().item(), halluc_ratio.min().item()))
    print("[Debug] lam_eff={:.4f} (lam={:.4f} * progress={:.4f})".format(lam_eff, lam, training_progress))

    # ================= 6. Compute the sequence-level log ratio =================
    chosen_log_ratios_per_token = policy_chosen_logps_per_token - reference_chosen_logps_per_token
    rejected_log_ratios_per_token = policy_rejected_logps_per_token - reference_rejected_logps_per_token

    chosen_log_ratio = (chosen_log_ratios_per_token * win_weighted_mask).sum(dim=-1)      # (B,)
    rejected_log_ratio = (rejected_log_ratios_per_token * rej_weighted_mask).sum(dim=-1)  # (B,)

    # ================= 7. Compute rewards and loss =================
    chosen_rewards = beta_chosen * chosen_log_ratio       # (B,)
    rejected_rewards = beta_rejected * rejected_log_ratio  # (B,)

    logits = chosen_rewards - rejected_rewards
    losses = -torch.nn.functional.logsigmoid(logits)

    print("[Debug] logits (reward margin): mean {:.4f}, max {:.4f}, min {:.4f}".format(
        logits.mean().item(), logits.max().item(), logits.min().item()))

    # ================= 8. Logging statistics =================
    avg_D_t = (D_t_rejected * rej_weighted_mask).sum() / (rej_weighted_mask.sum() + 1e-8)
    avg_beta_t = beta_rejected.mean()

    # Baseline: rewards under a purely static beta_base
    static_chosen_rewards = beta_base * chosen_log_ratio
    static_rejected_rewards = beta_base * rejected_log_ratio

    return losses, chosen_rewards.detach(), rejected_rewards.detach(), avg_D_t.detach(), avg_beta_t.detach(), static_chosen_rewards.detach(), static_rejected_rewards.detach()

def visual_contrast_loss(
    policy_win_logps_per_token: torch.FloatTensor,
    policy_mosaic_win_logps_per_token: torch.FloatTensor,
    reference_win_logps_per_token: torch.FloatTensor,
    reference_mosaic_win_logps_per_token: torch.FloatTensor,
    beta_base: float,
    tau: float,
    alpha: float,
    lam: float,
    win_weighted_mask: torch.FloatTensor,
    training_progress: float = 1.0,
) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Improved visual contrast loss:
    L_vc = -log σ(β · Σlog_ratio(original) - β_mosaic · Σlog_ratio(mosaic))

    where β_mosaic = β_base · (1 - λ · vision_ratio)
    - High vision_ratio (strong visual dependence in the positive sample) -> smaller β_mosaic -> weaker mosaic-side gradients -> less indirect suppression of positives
    - Low vision_ratio (the positive sample relies mainly on textual priors) -> β_mosaic ≈ β_base -> normal contrast
    """
    # ================= 1. Compute the visual dependency score D_t =================
    D_t_chosen = policy_win_logps_per_token - policy_mosaic_win_logps_per_token

    # ================= 2. Compute the dynamic threshold delta =================
    valid_count = win_weighted_mask.sum(dim=-1, keepdim=True).clamp(min=1)
    mu_D = (D_t_chosen * win_weighted_mask).sum(dim=-1, keepdim=True) / valid_count
    sigma_D = torch.sqrt(((D_t_chosen - mu_D) ** 2 * win_weighted_mask).sum(dim=-1, keepdim=True) / valid_count)
    delta = mu_D + alpha * sigma_D

    # ================= 3. Compute the token-level visual gate g_t =================
    g_t_chosen = torch.relu(torch.tanh((D_t_chosen - delta) / tau))  # (B, L)

    # ================= 4. Compute the visual-token ratio for positive samples =================
    visual_chosen_mask = (g_t_chosen > 0).float() * win_weighted_mask
    vision_ratio = visual_chosen_mask.sum(dim=-1) / win_weighted_mask.sum(dim=-1).clamp(min=1)  # (B,)

    # ================= 5. Compute the adaptive beta =================
    beta_orig = beta_base  # Fixed on the original-image branch
    lam_eff = lam * training_progress
    beta_mosaic = beta_base * (1.0 - lam_eff * vision_ratio)  # Scale the mosaic branch according to visual ratio
    # beta_mosaic = beta_base * (1.0 - 1.0 * vision_ratio)  # Scale the mosaic branch according to visual ratio
    beta_mosaic = torch.clamp(beta_mosaic, min=0.0)
    # beta_mosaic = beta_base

    print("[Debug VC] vision_ratio: mean {:.4f}, max {:.4f}, min {:.4f}".format(
        vision_ratio.mean().item(), vision_ratio.max().item(), vision_ratio.min().item()))
    # print("[Debug VC] beta_mosaic: mean {:.4f}, max {:.4f}, min {:.4f}".format(
    #     beta_mosaic.mean().item(), beta_mosaic.max().item(), beta_mosaic.min().item()))

    # ================= 6. Compute the log ratio =================
    orig_log_ratio_per_token = (policy_win_logps_per_token - reference_win_logps_per_token) * win_weighted_mask
    mosaic_log_ratio_per_token = (policy_mosaic_win_logps_per_token - reference_mosaic_win_logps_per_token) * win_weighted_mask

    orig_log_ratio_seq = orig_log_ratio_per_token.sum(dim=-1)      # (B,)
    mosaic_log_ratio_seq = mosaic_log_ratio_per_token.sum(dim=-1)  # (B,)

    # ================= 7. Compute rewards and loss =================
    orig_rewards = beta_orig * orig_log_ratio_seq
    mosaic_rewards = beta_mosaic * mosaic_log_ratio_seq

    logits = orig_rewards - mosaic_rewards
    losses = -torch.nn.functional.logsigmoid(logits)

    return losses, orig_rewards.detach(), mosaic_rewards.detach(), vision_ratio.detach()


def compute_weighted_logp(per_token_logp, labels, token_weight, use_average):
    loss_mask = (labels[:, 1:].clone() != -100)
    # print(f'compute wlogp {labels.shape} {loss_mask.shape}, {token_weight.shape}, {per_token_logp.shape}')
    weighted_mask = token_weight * loss_mask
    logp = (per_token_logp * weighted_mask).sum(-1)

    average_logp = logp / weighted_mask.sum(-1)
    if use_average:
        return average_logp
    return logp


def collect_preference_metrics(metrics, task,
                               chosen_rewards, rejected_rewards,
                               policy_rej_logp, policy_win_logp,
                               ref_rej_logp, ref_win_logp, reward_accuracies,
                               r_l_hat,eta,
                               preprocess_func,
                               static_chosen_rewards=None,
                               static_rejected_rewards=None
                               ):
    t = task
    metrics = {}
    metrics[f'rewards_{t}/chosen'] = preprocess_func(chosen_rewards)
    metrics[f'rewards_{t}/rejected'] = preprocess_func(rejected_rewards)
    metrics[f'logps_{t}/rejected'] = preprocess_func(policy_rej_logp)
    metrics[f'logps_{t}/chosen'] = preprocess_func(policy_win_logp)
    metrics[f'logps_{t}/ref_rejected'] = preprocess_func(ref_rej_logp)
    metrics[f'logps_{t}/ref_chosen'] = preprocess_func(ref_win_logp)
    metrics[f'rewards_{t}/accuracies'] = preprocess_func(
        reward_accuracies)
    metrics[f'rewards_{t}/margins'] = metrics[f'rewards_{t}/chosen'] - \
        metrics[f'rewards_{t}/rejected']
    # [Added] Log r_l_hat
    # The larger it is, the more strongly the sample is rejected
    # (or the more likely the reference considers it while the policy assigns low probability)
    metrics[f'rewards_{t}/r_l_hat'] = preprocess_func(r_l_hat)
    metrics[f'rewards_{t}/eta'] = preprocess_func(eta)
    if static_chosen_rewards is not None and static_rejected_rewards is not None:
        metrics[f'rewards_static_{t}/chosen'] = preprocess_func(static_chosen_rewards)
        metrics[f'rewards_static_{t}/rejected'] = preprocess_func(static_rejected_rewards)
        metrics[f'rewards_static_{t}/margins'] = metrics[f'rewards_static_{t}/chosen'] - metrics[f'rewards_static_{t}/rejected']
    return metrics


def get_beta_and_logps(data_dict, model, args, is_minicpm=False, is_llava15=False):
    win_input_ids = data_dict.pop('win_input_ids')
    rej_input_ids = data_dict.pop('rej_input_ids')

    win_labels = data_dict.pop('win_labels')
    rej_labels = data_dict.pop('rej_labels')

    win_attention_mask = data_dict.pop('win_attention_mask')
    rej_attention_mask = data_dict.pop('rej_attention_mask')

    ref_win_avg_logp = data_dict.pop('ref_win_avg_logp')
    ref_rej_avg_logp = data_dict.pop('ref_rej_avg_logp')
    ref_win_logp = data_dict.pop('ref_win_logp')
    ref_rej_logp = data_dict.pop('ref_rej_logp')
    ref_win_per_token_logp = data_dict.pop('ref_win_per_token_logp')
    ref_rej_per_token_logp = data_dict.pop('ref_rej_per_token_logp')
    data_dict.pop('ref_win_mosaic_per_token_logp', None)
    data_dict.pop('ref_rej_mosaic_per_token_logp', None)
    if args.dpo_use_average:
        ref_win_logp = ref_win_avg_logp
        ref_rej_logp = ref_rej_avg_logp

    beta = data_dict.pop('beta')
    if args.task == 'DPO':
        images = data_dict.pop('images')
        if is_minicpm:
            # print(data_dict.keys())
            data_dict.pop('win_context_ids')
            data_dict.pop('rej_context_ids')
            concatenated_images = images
        else:
            concatenated_images = torch.cat([images, images], dim=0)
    elif args.task == 'KTO':
        win_images = data_dict.pop('win_images')
        rej_images = data_dict.pop('rej_images')
        concatenated_images = torch.cat([win_images, rej_images], dim=0)

    concatenated_input_ids = data_dict.pop('concatenated_input_ids')
    concatenated_labels = data_dict.pop('concatenated_labels')
    concatenated_attention_mask = data_dict.pop('concatenated_attention_mask')
    concatenated_attention_mask = None

    win_token_weight = data_dict.pop('win_token_weight')
    rej_token_weight = data_dict.pop('rej_token_weight')
    concatenated_token_weight = data_dict.pop('concatenated_token_weight')
    data_dict.pop('rej_hallucination_mask', None)
    if is_llava15:
        if args.train_lora:
            (
                _,
                _,
                _,
                _,
                concatenated_inputs_embeds,
                concatenated_labels
            ) = model.module.prepare_inputs_labels_for_multimodal(
                input_ids=concatenated_input_ids,
                position_ids=None,
                attention_mask=None,
                past_key_values=None,
                labels=concatenated_labels,
                images=concatenated_images,
            )
        else:
            (
                _,
                _,
                _,
                _,
                concatenated_inputs_embeds,
                concatenated_labels
            ) = model.prepare_inputs_labels_for_multimodal(
                input_ids=concatenated_input_ids,
                position_ids=None,
                attention_mask=None,
                past_key_values=None,
                labels=concatenated_labels,
                images=concatenated_images,
            )
        output = model(
            inputs_embeds=concatenated_inputs_embeds,
            labels=None,
            **data_dict,
        )
        log_prob, average_log_prob = get_batch_logps(
            output.logits.float(), concatenated_labels, return_per_token_logp=False)
        if args.dpo_use_average:
            concatenated_logp = average_log_prob
        else:
            concatenated_logp =log_prob
    else:
        concatenated_logp = forward_DPO(model,
                                        concatenated_input_ids,
                                        concatenated_labels,
                                        concatenated_attention_mask,
                                        concatenated_images,
                                        token_weighted=args.dpo_token_weighted,
                                        dpo_use_average=args.dpo_use_average,
                                        is_minicpm=is_minicpm,
                                        **data_dict)
    win_size = win_input_ids.shape[0]
    rej_size = rej_input_ids.shape[0]
    assert win_size == rej_size

    if args.dpo_token_weighted:
        if is_llava15:
            raise NotImplementedError
        # print(f'compute_loss win {win_input_ids.shape} {win_labels.shape} {ref_win_per_token_logp.shape} {win_token_weight.shape}', flush=True)
        # print(f'compute_loss rej {rej_input_ids.shape} {rej_labels.shape} {ref_rej_per_token_logp.shape} {rej_token_weight.shape}', flush=True)
        # print(f'compute_loss cat {concatenated_input_ids.shape} {concatenated_labels.shape} {concatenated_logp.shape} {concatenated_token_weight.shape}', flush=True)

        # for i in range(len(ref_win_per_token_logp)):
        #     print(f'compuate loss {i} win_input_ids={win_input_ids[i]}\nwin_labels={win_labels[i]}\nwin_per_token_logp={ref_win_per_token_logp[i]}\nwin_token_weight={win_token_weight[i]}\n', flush=True)
        #     print(f'compuate loss {i} rej_input_ids={rej_input_ids[i]}\nrej_labels={rej_labels[i]}\nrej_per_token_logp={ref_rej_per_token_logp[i]}\nrej_token_weight={rej_token_weight[i]}\n', flush=True)
        ref_win_logp = compute_weighted_logp(
            ref_win_per_token_logp, win_labels, win_token_weight, args.dpo_use_average)
        ref_rej_logp = compute_weighted_logp(
            ref_rej_per_token_logp, rej_labels, rej_token_weight, args.dpo_use_average)
        concatenated_logp = compute_weighted_logp(
            concatenated_logp, concatenated_labels, concatenated_token_weight, args.dpo_use_average)

        if torch.any(torch.isnan(ref_win_logp)):
            print(f'ref_win_logp fail', flush=True)
            exit()
        if torch.any(torch.isnan(ref_rej_logp)):
            print(f'ref_rej_logp fail', flush=True)
            exit()
        if torch.any(torch.isnan(concatenated_logp)):
            print(f'concatenated_logp fail', flush=True)
            exit()

    policy_win_logp, policy_rej_logp = concatenated_logp.split(
        [win_size, rej_size])
    return policy_win_logp, policy_rej_logp, ref_win_logp, ref_rej_logp, beta



class LLaVA15DPOTrainer(ZephyrTrainer):

    def compute_loss(self, model: Module, inputs: dict, return_outputs=False):
        if self.args.past_index >= 0:
            raise NotImplementedError

        def gather_and_do_mean(x):
            return self._nested_gather(x.mean()).mean().item()

        if not hasattr(self, '_accumulated_metrics'):
            self._accumulated_metrics = {}
            self._accumulate_count = 0

        def accumulate_metrics(metrics):
            for k, v in metrics.items():
                if k not in self._accumulated_metrics:
                    self._accumulated_metrics[k] = 0.0
                self._accumulated_metrics[k] += v
            self._accumulate_count += 1
            if self._accumulate_count >= self.args.gradient_accumulation_steps:
                avg_metrics = {k: v / self._accumulate_count for k, v in self._accumulated_metrics.items()}
                self.log(avg_metrics)
                self._accumulated_metrics = {}
                self._accumulate_count = 0

        # ==================== Pluggable VG-DPO switch ====================
        use_vg_dpo = getattr(self.args, "use_vg_dpo", False)

        if use_vg_dpo:
            # ==========================================
            # [VG-DPO branch] token-level dynamic weighting
            # ==========================================
            win_input_ids = inputs['win_input_ids']
            rej_input_ids = inputs['rej_input_ids']
            win_labels = inputs['win_labels']
            rej_labels = inputs['rej_labels']
            
            concatenated_input_ids = inputs['concatenated_input_ids']
            concatenated_labels = inputs['concatenated_labels']
            
            if self.args.task == 'DPO':
                images = inputs['images']
                concatenated_images = torch.cat([images, images], dim=0)
            elif self.args.task == 'KTO':
                win_images = inputs['win_images']
                rej_images = inputs['rej_images']
                concatenated_images = torch.cat([win_images, rej_images], dim=0)
            
            # [Core change] Use GPU interpolation to generate the mosaic image v' on the fly,
            # fully replacing the previous black-screen `zeros_like`
            mosaic_size = getattr(self.args, "vg_mosaic_size", 16)

            # 1. Downsample to the mosaic size (destroy local detail)
            small_imgs = torch.nn.functional.interpolate(
                concatenated_images, size=(mosaic_size, mosaic_size), 
                mode='bilinear', align_corners=False
            )
            # 2. Upsample back to the original size (forming mosaic blocks) while keeping the input shape unchanged
            dummy_images = torch.nn.functional.interpolate(
                small_imgs, size=concatenated_images.shape[-2:], 
                mode='nearest'
            )

            # Internal helper: run one forward pass and return token-level logp plus expanded labels
            def _get_per_token_logp(img_input):
                if self.args.train_lora:
                    _, _, _, _, inputs_embeds, expanded_labels = model.module.prepare_inputs_labels_for_multimodal(
                        input_ids=concatenated_input_ids, position_ids=None, attention_mask=None,
                        past_key_values=None, labels=concatenated_labels, images=img_input,
                    )
                else:
                    _, _, _, _, inputs_embeds, expanded_labels = model.prepare_inputs_labels_for_multimodal(
                        input_ids=concatenated_input_ids, position_ids=None, attention_mask=None,
                        past_key_values=None, labels=concatenated_labels, images=img_input,
                    )
                # Filter out unused keys that would interfere with the kwargs forward pass
                ignore_keys = ['images', 'win_images', 'rej_images', 'win_input_ids', 'rej_input_ids',
                               'win_labels', 'rej_labels', 'ref_win_avg_logp', 'ref_rej_avg_logp',
                               'ref_win_logp', 'ref_rej_logp', 'ref_win_per_token_logp', 'ref_rej_per_token_logp',
                               'ref_win_mosaic_per_token_logp', 'ref_rej_mosaic_per_token_logp',
                               'beta', 'concatenated_input_ids', 'concatenated_labels', 'concatenated_attention_mask',
                               'win_attention_mask', 'rej_attention_mask', 'win_token_weight', 'rej_token_weight',
                               'concatenated_token_weight', 'win_context_ids', 'rej_context_ids','rej_hallucination_mask']
                forward_kwargs = {k: v for k, v in inputs.items() if k not in ignore_keys}
                
                output = model(inputs_embeds=inputs_embeds, labels=None, **forward_kwargs)
                
                # [Core fix 1] Pass `expanded_labels` to fix the sequence-length mismatch AssertionError
                logps = get_batch_logps(output.logits.float(), expanded_labels, return_per_token_logp=True)
                return logps, expanded_labels

            # 1. Run the forward pass to get the expanded logps
            policy_logp_expanded, expanded_labels = _get_per_token_logp(concatenated_images)
            # Mosaic forward doesn't need gradients (only used for D_t computation)
            with torch.no_grad():
                policy_empty_logp_expanded, _ = _get_per_token_logp(dummy_images)
            policy_empty_logp_expanded = policy_empty_logp_expanded.detach()
            
            # [Core fix 2] Restore shape alignment
            # We need to map the expanded logps (e.g. length 777) back to the pre-expansion
            # shape (e.g. length 202) so they can be multiplied with ref_logp and weights
            B, L_unexpanded = concatenated_labels.shape
            policy_logp_per_token = torch.zeros((B, L_unexpanded - 1), dtype=policy_logp_expanded.dtype, device=policy_logp_expanded.device)
            policy_empty_logp_per_token = torch.zeros_like(policy_logp_per_token)
            
            expanded_loss_mask = expanded_labels[:, 1:] != -100
            unexpanded_loss_mask = concatenated_labels[:, 1:] != -100
            
            # Because only the image tokens (-100) in the prompt were expanded,
            # the number of valid response tokens stays exactly the same
            # Use boolean indexing to place the predictions back into their matching unexpanded positions
            policy_logp_per_token[unexpanded_loss_mask] = policy_logp_expanded[expanded_loss_mask]
            policy_empty_logp_per_token[unexpanded_loss_mask] = policy_empty_logp_expanded[expanded_loss_mask]
            
            # All subsequent splitting and computation use the restored shape
            win_size = win_input_ids.shape[0]
            rej_size = rej_input_ids.shape[0]
            
            policy_win_logp, policy_rej_logp = policy_logp_per_token.split([win_size, rej_size])
            policy_empty_win_logp, policy_empty_rej_logp = policy_empty_logp_per_token.split([win_size, rej_size])
            
            ref_win_per_token_logp = inputs['ref_win_per_token_logp']
            ref_rej_per_token_logp = inputs['ref_rej_per_token_logp']
            
            L_win_logp = ref_win_per_token_logp.shape[1]
            L_rej_logp = ref_rej_per_token_logp.shape[1]
            
            policy_win_logp = policy_win_logp[:, :L_win_logp]
            policy_rej_logp = policy_rej_logp[:, :L_rej_logp]
            policy_empty_win_logp = policy_empty_win_logp[:, :L_win_logp]
            policy_empty_rej_logp = policy_empty_rej_logp[:, :L_rej_logp]
            # Get the beta scalar and other hyperparameters
            beta_base = inputs['beta'][0].item() if isinstance(inputs['beta'], torch.Tensor) else inputs['beta']
            tau = getattr(self.args, "vg_tau", 0.5)
            vg_alpha = getattr(self.args, "vg_alpha", 1.0)
            vg_lambda = getattr(self.args, "vg_lambda", 1.0)
            
            # Compute token masks and weights
            win_loss_mask = (win_labels[:, 1:].clone() != -100)
            rej_loss_mask = (rej_labels[:, 1:].clone() != -100)
            win_weighted_mask = inputs['win_token_weight'] * win_loss_mask
            rej_weighted_mask = inputs['rej_token_weight'] * rej_loss_mask

            # [Core change] Get `rej_hallucination_mask` from the dataloader
            rej_hallucination_mask = inputs.get('rej_hallucination_mask', None)
            if rej_hallucination_mask is not None:
                rej_hallucination_mask = rej_hallucination_mask[:, :L_rej_logp]
            
            # Get reference mosaic logps (to stabilize D_t computation)
            ref_win_mosaic_per_token_logp = inputs.get('ref_win_mosaic_per_token_logp', None)
            ref_rej_mosaic_per_token_logp = inputs.get('ref_rej_mosaic_per_token_logp', None)
            if ref_win_mosaic_per_token_logp is not None:
                ref_win_mosaic_per_token_logp = ref_win_mosaic_per_token_logp[:, :L_win_logp]
            if ref_rej_mosaic_per_token_logp is not None:
                ref_rej_mosaic_per_token_logp = ref_rej_mosaic_per_token_logp[:, :L_rej_logp]

            # Compute training progress: linear warmup during the first epoch, then fixed at 1.0
            steps_per_epoch = len(self.train_dataset) // (self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps * max(1, self.args.world_size))
            steps_per_epoch = max(steps_per_epoch, 1)
            training_progress = min(self.state.global_step / steps_per_epoch, 1.0)
            training_progress = 1.0

            # Compute the core VG-DPO loss
            losses, chosen_rewards, rejected_rewards, avg_D_t, avg_beta_t,static_chosen_rewards, static_rejected_rewards = vg_dpo_loss(
                policy_win_logp, policy_rej_logp,
                policy_empty_win_logp, policy_empty_rej_logp,
                ref_win_per_token_logp, ref_rej_per_token_logp,
                beta_base, tau, vg_alpha, vg_lambda,
                win_weighted_mask, rej_weighted_mask,
                rej_hallucination_mask,
                ref_mosaic_chosen_logps_per_token=ref_win_mosaic_per_token_logp,
                ref_mosaic_rejected_logps_per_token=ref_rej_mosaic_per_token_logp,
                training_progress=training_progress,
            )

            # ================= Visual contrast loss L_new =================
            vg_vc_weight = getattr(self.args, "vg_visual_contrast_weight", 0.0)
            vc_loss_val = torch.tensor(0.0, device=losses.device)
            vc_orig_rewards = torch.zeros_like(chosen_rewards)
            vc_mosaic_rewards = torch.zeros_like(chosen_rewards)

            if vg_vc_weight > 0.0:
                ref_win_mosaic_per_token_logp = inputs.get('ref_win_mosaic_per_token_logp', None)
                if ref_win_mosaic_per_token_logp is not None:
                    ref_win_mosaic_per_token_logp = ref_win_mosaic_per_token_logp[:, :L_win_logp]
                    vc_losses, vc_orig_rewards, vc_mosaic_rewards, vc_vision_ratio = visual_contrast_loss(
                        policy_win_logp,
                        policy_empty_win_logp,
                        ref_win_per_token_logp,
                        ref_win_mosaic_per_token_logp,
                        beta_base, tau, vg_alpha, vg_lambda,
                        win_weighted_mask,
                        training_progress=training_progress,
                    )
                    vc_loss_val = vc_losses.mean()
                    print("[Debug] VC loss: {:.4f}, orig_reward: {:.4f}, mosaic_reward: {:.4f}, vision_ratio: {:.4f}".format(
                        vc_loss_val.item(), vc_orig_rewards.mean().item(), vc_mosaic_rewards.mean().item(), vc_vision_ratio.mean().item()))
                else:
                    print("[Warning] vg_visual_contrast_weight > 0 but ref_win_mosaic_per_token_logp is missing; skipping visual contrast loss")
            # ======================================================

            # Convert back to sequence-level logp for metrics and optional SFT loss
            seq_policy_win_logp = (policy_win_logp * win_weighted_mask).sum(-1)
            seq_policy_rej_logp = (policy_rej_logp * rej_weighted_mask).sum(-1)
            seq_ref_win_logp = (ref_win_per_token_logp * win_weighted_mask).sum(-1)
            seq_ref_rej_logp = (ref_rej_per_token_logp * rej_weighted_mask).sum(-1)

            if self.args.dpo_use_average:
                seq_policy_win_logp /= win_weighted_mask.sum(-1)
                seq_policy_rej_logp /= rej_weighted_mask.sum(-1)
                seq_ref_win_logp /= win_weighted_mask.sum(-1)
                seq_ref_rej_logp /= rej_weighted_mask.sum(-1)

            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            SFT_weight = float(os.environ.get('SFT_weight', 0.0))
            DPO_weight = float(os.environ.get('DPO_weight', 1.0))
            loss = DPO_weight * losses.mean() + vg_vc_weight * vc_loss_val - SFT_weight * seq_policy_win_logp.mean()

            t = 'train' if model.training else 'test'
            metrics = {}
            metrics = collect_preference_metrics(metrics, t, chosen_rewards, rejected_rewards,
                                                 seq_policy_rej_logp, seq_policy_win_logp,
                                                 seq_ref_rej_logp, seq_ref_win_logp, reward_accuracies,
                                                 avg_D_t, avg_beta_t,
                                                 gather_and_do_mean,
                                                 static_chosen_rewards=static_chosen_rewards,
                                                 static_rejected_rewards=static_rejected_rewards)
            # Log metrics for the visual contrast loss
            if vg_vc_weight > 0.0:
                metrics[f'visual_contrast_{t}/loss'] = gather_and_do_mean(vc_loss_val.unsqueeze(0))
                metrics[f'visual_contrast_{t}/orig_rewards'] = gather_and_do_mean(vc_orig_rewards)
                metrics[f'visual_contrast_{t}/mosaic_rewards'] = gather_and_do_mean(vc_mosaic_rewards)
                metrics[f'visual_contrast_{t}/margin'] = metrics[f'visual_contrast_{t}/orig_rewards'] - metrics[f'visual_contrast_{t}/mosaic_rewards']
                metrics[f'visual_contrast_{t}/vision_ratio'] = gather_and_do_mean(vc_vision_ratio)
            accumulate_metrics(metrics)
            print("VG-DPO is running" + (f" + visual contrast loss (weight={vg_vc_weight})" if vg_vc_weight > 0.0 else ""))

            return loss

        else:
            # ==========================================
            # [Original DPO branch] keep the original logic completely unchanged
            # ==========================================
            data_dict = inputs
            policy_win_logp, policy_rej_logp, ref_win_logp, ref_rej_logp, beta = get_beta_and_logps(
                data_dict, model, self.args, is_llava15=True)
            
            alpha = getattr(self.args, "dpo_alpha", 0.0)
            losses, chosen_rewards, rejected_rewards, r_l_hat, eta = dpo_loss(policy_win_logp,
                                                                policy_rej_logp,
                                                                ref_win_logp,
                                                                ref_rej_logp,
                                                                beta=beta,
                                                                alpha=alpha)
            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            SFT_weight = float(os.environ.get('SFT_weight', 0.0))
            DPO_weight = float(os.environ.get('DPO_weight', 1.0))
            loss = DPO_weight * losses.mean() - SFT_weight * policy_win_logp.mean()

            t = 'train' if model.training else 'test'
            metrics = {}
            metrics = collect_preference_metrics(metrics, t, chosen_rewards, rejected_rewards,
                                                 policy_rej_logp, policy_win_logp,
                                                 ref_rej_logp, ref_win_logp, reward_accuracies,
                                                 r_l_hat, eta,
                                                 gather_and_do_mean)
            accumulate_metrics(metrics)

            return loss


class ProbeMonitorCallback(TrainerCallback):
    """Run a forward pass on probe samples every N steps and record only policy logp (without relying on ref logp)."""

    def __init__(self, probe_dataset, data_collator, args, dpo_beta=0.1, is_llava15=True):
        self.probe_dataset = probe_dataset
        self.data_collator = data_collator
        self.probe_eval_steps = args.probe_eval_steps
        self.dpo_use_average = getattr(args, 'dpo_use_average', False)
        self.is_llava15 = is_llava15
        self._dataloader = None
        self._tb_writer = None

    def _get_dataloader(self):
        if self._dataloader is None:
            self._dataloader = DataLoader(
                self.probe_dataset,
                batch_size=4,
                shuffle=False,
                collate_fn=self.data_collator,
                num_workers=0,
            )
        return self._dataloader

    def _get_tb_writer(self, args):
        if self._tb_writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter
                log_dir = args.logging_dir
                if log_dir:
                    self._tb_writer = SummaryWriter(log_dir=log_dir)
            except Exception:
                pass
        return self._tb_writer

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.probe_eval_steps != 0:
            return
        if model is None:
            return

        was_training = model.training
        model.eval()

        total_chosen_logp = 0.0
        total_rejected_logp = 0.0
        total_samples = 0

        dataloader = self._get_dataloader()

        with torch.no_grad():
            for batch in dataloader:
                data_dict = {}
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        data_dict[k] = v.cuda()
                    else:
                        data_dict[k] = v

                images = data_dict['images']

                try:
                    if self.is_llava15:
                        if hasattr(model, 'module'):
                            prepare_fn = model.module.prepare_inputs_labels_for_multimodal
                        else:
                            prepare_fn = model.prepare_inputs_labels_for_multimodal

                        # Win forward
                        _, _, _, _, win_embeds, win_exp_labels = prepare_fn(
                            input_ids=data_dict['win_input_ids'], position_ids=None,
                            attention_mask=None, past_key_values=None,
                            labels=data_dict['win_labels'], images=images,
                        )
                        win_out = model(inputs_embeds=win_embeds, labels=None)
                        win_logp, win_avg_logp = get_batch_logps(
                            win_out.logits.float(), win_exp_labels, return_per_token_logp=False)

                        # Rej forward (reuse same images, no duplicate vision tower)
                        _, _, _, _, rej_embeds, rej_exp_labels = prepare_fn(
                            input_ids=data_dict['rej_input_ids'], position_ids=None,
                            attention_mask=None, past_key_values=None,
                            labels=data_dict['rej_labels'], images=images,
                        )
                        rej_out = model(inputs_embeds=rej_embeds, labels=None)
                        rej_logp, rej_avg_logp = get_batch_logps(
                            rej_out.logits.float(), rej_exp_labels, return_per_token_logp=False)
                    else:
                        # Muffin: separate forward, share same images (vision tower runs twice but no image duplication)
                        win_out = model(input_ids=data_dict['win_input_ids'], labels=None, images=images)
                        win_logp, win_avg_logp = get_batch_logps(
                            win_out.logits.float(), data_dict['win_labels'], return_per_token_logp=False)

                        rej_out = model(input_ids=data_dict['rej_input_ids'], labels=None, images=images)
                        rej_logp, rej_avg_logp = get_batch_logps(
                            rej_out.logits.float(), data_dict['rej_labels'], return_per_token_logp=False)

                    if self.dpo_use_average:
                        policy_win_logp, policy_rej_logp = win_avg_logp, rej_avg_logp
                    else:
                        policy_win_logp, policy_rej_logp = win_logp, rej_logp

                except Exception as e:
                    if is_main_process():
                        import traceback
                        print(f"[ProbeMonitor] Forward pass error: {e}\n{traceback.format_exc()}", flush=True)
                    continue

                total_chosen_logp += policy_win_logp.sum().item()
                total_rejected_logp += policy_rej_logp.sum().item()
                total_samples += data_dict['win_input_ids'].shape[0]

        if was_training:
            model.train()

        if total_samples == 0:
            return

        if torch.distributed.is_initialized():
            stats = torch.tensor(
                [total_chosen_logp, total_rejected_logp, total_samples],
                device='cuda', dtype=torch.float64
            )
            torch.distributed.all_reduce(stats)
            total_chosen_logp = stats[0].item()
            total_rejected_logp = stats[1].item()
            total_samples = stats[2].item()

        avg_chosen_logp = total_chosen_logp / total_samples
        avg_rejected_logp = total_rejected_logp / total_samples

        if is_main_process():
            tb_writer = self._get_tb_writer(args)
            if tb_writer is not None:
                step = state.global_step
                tb_writer.add_scalar('probe/avg_chosen_logp', avg_chosen_logp, step)
                tb_writer.add_scalar('probe/avg_rejected_logp', avg_rejected_logp, step)
                tb_writer.flush()

            print(f"[ProbeMonitor] Step {state.global_step}: "
                  f"chosen_logp={avg_chosen_logp:.4f}, rejected_logp={avg_rejected_logp:.4f}",
                  flush=True)


class MuffinVGDPOTrainer(ZephyrTrainer):
    """
    VG-DPO Trainer for Muffin (BEiT3) model.
    Key difference from LLaVA15DPOTrainer: Muffin processes images inside
    model.forward(input_ids=, images=) directly, so no prepare_inputs_labels_for_multimodal
    and no logp expansion/realignment needed.

    Also overrides create_optimizer_and_scheduler to set zero LR for BEiT3
    position embeddings (.A) and vision_embed, matching CHiP's MuffinTrainer.
    """

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
        from transformers.trainer_pt_utils import get_parameter_names

        model = self.model

        decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]

        def should_zero_lr(param_name: str):
            if 'beit3' in param_name:
                if '.A' in param_name:
                    return True
                if 'beit3.vision_embed' in param_name:
                    return True
            return False

        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in model.named_parameters() if (p.requires_grad and should_zero_lr(n))
                ],
                "weight_decay": self.args.weight_decay,
                "lr": 0.0,
                "initial_lr": 0.0,
            },
            {
                "params": [
                    p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad and not should_zero_lr(n))
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad and not should_zero_lr(n))
                ],
                "weight_decay": 0.0,
            },
        ]

        if is_main_process():
            zero_lr_params = [n for n, p in model.named_parameters() if p.requires_grad and should_zero_lr(n)]
            print(f'[MuffinVGDPOTrainer] Zero LR params ({len(zero_lr_params)}): {zero_lr_params[:5]}...', flush=True)

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        self.scheduler = self.create_scheduler(num_training_steps=num_training_steps, optimizer=self.optimizer)
        print(f'[MuffinVGDPOTrainer] LR scheduler: {str(self.scheduler)}', flush=True)

    def compute_loss(self, model, inputs, return_outputs=False):
        if self.args.past_index >= 0:
            raise NotImplementedError

        def gather_and_do_mean(x):
            return self._nested_gather(x.mean()).mean().item()

        # Accumulate metrics and emit them together at logging time
        # to avoid sawtooth artifacts caused by gradient accumulation
        if not hasattr(self, '_accumulated_metrics'):
            self._accumulated_metrics = {}
            self._accumulate_count = 0

        def accumulate_metrics(metrics):
            for k, v in metrics.items():
                if k not in self._accumulated_metrics:
                    self._accumulated_metrics[k] = 0.0
                self._accumulated_metrics[k] += v
            self._accumulate_count += 1

            # Output the average on the last step of gradient accumulation
            if self._accumulate_count >= self.args.gradient_accumulation_steps:
                avg_metrics = {k: v / self._accumulate_count for k, v in self._accumulated_metrics.items()}
                self.log(avg_metrics)
                self._accumulated_metrics = {}
                self._accumulate_count = 0

        use_vg_dpo = getattr(self.args, "use_vg_dpo", False)

        if use_vg_dpo:
            win_input_ids = inputs['win_input_ids']
            rej_input_ids = inputs['rej_input_ids']
            win_labels = inputs['win_labels']
            rej_labels = inputs['rej_labels']

            concatenated_input_ids = inputs['concatenated_input_ids']
            concatenated_labels = inputs['concatenated_labels']

            if self.args.task == 'DPO':
                images = inputs['images']
                concatenated_images = torch.cat([images, images], dim=0)
            elif self.args.task == 'KTO':
                win_images = inputs['win_images']
                rej_images = inputs['rej_images']
                concatenated_images = torch.cat([win_images, rej_images], dim=0)

            # Generate mosaic images (float32 to avoid NaN in interpolation)
            mosaic_size = getattr(self.args, "vg_mosaic_size", 16)
            small_imgs = F.interpolate(
                concatenated_images.float(), size=(mosaic_size, mosaic_size),
                mode='bilinear', align_corners=False).to(concatenated_images.dtype)
            dummy_images = F.interpolate(
                small_imgs.float(), size=concatenated_images.shape[-2:], mode='nearest').to(concatenated_images.dtype)

            # Muffin forward: direct forward, no expansion/realignment needed
            ignore_keys = [
                'images', 'win_images', 'rej_images', 'win_input_ids', 'rej_input_ids',
                'win_labels', 'rej_labels', 'ref_win_avg_logp', 'ref_rej_avg_logp',
                'ref_win_logp', 'ref_rej_logp', 'ref_win_per_token_logp', 'ref_rej_per_token_logp',
                'ref_win_mosaic_per_token_logp', 'ref_rej_mosaic_per_token_logp',
                'beta', 'concatenated_input_ids', 'concatenated_labels', 'concatenated_attention_mask',
                'win_attention_mask', 'rej_attention_mask', 'win_token_weight', 'rej_token_weight',
                'concatenated_token_weight', 'win_context_ids', 'rej_context_ids', 'rej_hallucination_mask',
            ]

            def _get_per_token_logp(img_input):
                output = model(
                    input_ids=concatenated_input_ids,
                    labels=None,
                    images=img_input,
                )
                # Cast to float32 before log_softmax to avoid NaN in float16
                logps = get_batch_logps(output.logits.float(), concatenated_labels, return_per_token_logp=True)
                return logps

            policy_logp_per_token = _get_per_token_logp(concatenated_images)
            # Mosaic forward doesn't need gradients (only used for D_t computation)
            with torch.no_grad():
                policy_empty_logp_per_token = _get_per_token_logp(dummy_images)
            policy_empty_logp_per_token = policy_empty_logp_per_token.detach()

            win_size = win_input_ids.shape[0]
            rej_size = rej_input_ids.shape[0]

            policy_win_logp, policy_rej_logp = policy_logp_per_token.split([win_size, rej_size])
            policy_empty_win_logp, policy_empty_rej_logp = policy_empty_logp_per_token.split([win_size, rej_size])

            ref_win_per_token_logp = inputs['ref_win_per_token_logp']
            ref_rej_per_token_logp = inputs['ref_rej_per_token_logp']

            L_win_logp = ref_win_per_token_logp.shape[1]
            L_rej_logp = ref_rej_per_token_logp.shape[1]

            policy_win_logp = policy_win_logp[:, :L_win_logp]
            policy_rej_logp = policy_rej_logp[:, :L_rej_logp]
            policy_empty_win_logp = policy_empty_win_logp[:, :L_win_logp]
            policy_empty_rej_logp = policy_empty_rej_logp[:, :L_rej_logp]

            beta_base = inputs['beta'][0].item() if isinstance(inputs['beta'], torch.Tensor) else inputs['beta']
            tau = getattr(self.args, "vg_tau", 0.5)
            vg_alpha = getattr(self.args, "vg_alpha", 1.0)
            vg_lambda = getattr(self.args, "vg_lambda", 1.0)

            win_loss_mask = (win_labels[:, 1:].clone() != -100)
            rej_loss_mask = (rej_labels[:, 1:].clone() != -100)
            win_weighted_mask = inputs['win_token_weight'] * win_loss_mask
            rej_weighted_mask = inputs['rej_token_weight'] * rej_loss_mask

            rej_hallucination_mask = inputs.get('rej_hallucination_mask', None)
            if rej_hallucination_mask is not None:
                rej_hallucination_mask = rej_hallucination_mask[:, :L_rej_logp]

            ref_win_mosaic_per_token_logp = inputs.get('ref_win_mosaic_per_token_logp', None)
            ref_rej_mosaic_per_token_logp = inputs.get('ref_rej_mosaic_per_token_logp', None)
            if ref_win_mosaic_per_token_logp is not None:
                ref_win_mosaic_per_token_logp = ref_win_mosaic_per_token_logp[:, :L_win_logp]
            if ref_rej_mosaic_per_token_logp is not None:
                ref_rej_mosaic_per_token_logp = ref_rej_mosaic_per_token_logp[:, :L_rej_logp]

            steps_per_epoch = len(self.train_dataset) // (
                self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps * max(1, self.args.world_size))
            steps_per_epoch = max(steps_per_epoch, 1)
            training_progress = min(self.state.global_step / steps_per_epoch, 1.0)
            training_progress = 1.0

            losses, chosen_rewards, rejected_rewards, avg_D_t, avg_beta_t, static_chosen_rewards, static_rejected_rewards = vg_dpo_loss(
                policy_win_logp, policy_rej_logp,
                policy_empty_win_logp, policy_empty_rej_logp,
                ref_win_per_token_logp, ref_rej_per_token_logp,
                beta_base, tau, vg_alpha, vg_lambda,
                win_weighted_mask, rej_weighted_mask,
                rej_hallucination_mask,
                ref_mosaic_chosen_logps_per_token=ref_win_mosaic_per_token_logp,
                ref_mosaic_rejected_logps_per_token=ref_rej_mosaic_per_token_logp,
                training_progress=training_progress,
            )

            # Visual contrast loss
            vg_vc_weight = getattr(self.args, "vg_visual_contrast_weight", 0.0)
            vc_loss_val = torch.tensor(0.0, device=losses.device)
            vc_orig_rewards = torch.zeros_like(chosen_rewards)
            vc_mosaic_rewards = torch.zeros_like(chosen_rewards)

            if vg_vc_weight > 0.0:
                ref_win_mosaic = inputs.get('ref_win_mosaic_per_token_logp', None)
                if ref_win_mosaic is not None:
                    ref_win_mosaic = ref_win_mosaic[:, :L_win_logp]
                    vc_losses, vc_orig_rewards, vc_mosaic_rewards, vc_vision_ratio = visual_contrast_loss(
                        policy_win_logp, policy_empty_win_logp,
                        ref_win_per_token_logp, ref_win_mosaic,
                        beta_base, tau, vg_alpha, vg_lambda,
                        win_weighted_mask, training_progress=training_progress,
                    )
                    vc_loss_val = vc_losses.mean()

            seq_policy_win_logp = (policy_win_logp * win_weighted_mask).sum(-1)
            seq_policy_rej_logp = (policy_rej_logp * rej_weighted_mask).sum(-1)
            seq_ref_win_logp = (ref_win_per_token_logp * win_weighted_mask).sum(-1)
            seq_ref_rej_logp = (ref_rej_per_token_logp * rej_weighted_mask).sum(-1)

            if self.args.dpo_use_average:
                seq_policy_win_logp /= win_weighted_mask.sum(-1)
                seq_policy_rej_logp /= rej_weighted_mask.sum(-1)
                seq_ref_win_logp /= win_weighted_mask.sum(-1)
                seq_ref_rej_logp /= rej_weighted_mask.sum(-1)

            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            SFT_weight = float(os.environ.get('SFT_weight', 0.0))
            DPO_weight = float(os.environ.get('DPO_weight', 1.0))
            loss = DPO_weight * losses.mean() + vg_vc_weight * vc_loss_val - SFT_weight * seq_policy_win_logp.mean()

            t = 'train' if model.training else 'test'
            metrics = collect_preference_metrics(
                {}, t, chosen_rewards, rejected_rewards,
                seq_policy_rej_logp, seq_policy_win_logp,
                seq_ref_rej_logp, seq_ref_win_logp, reward_accuracies,
                avg_D_t, avg_beta_t, gather_and_do_mean,
                static_chosen_rewards=static_chosen_rewards,
                static_rejected_rewards=static_rejected_rewards)
            if vg_vc_weight > 0.0:
                metrics[f'visual_contrast_{t}/loss'] = gather_and_do_mean(vc_loss_val.unsqueeze(0))
                metrics[f'visual_contrast_{t}/orig_rewards'] = gather_and_do_mean(vc_orig_rewards)
                metrics[f'visual_contrast_{t}/mosaic_rewards'] = gather_and_do_mean(vc_mosaic_rewards)
            accumulate_metrics(metrics)
            return loss

        else:
            # Standard DPO fallback (Muffin uses forward_DPO directly)
            data_dict = inputs
            policy_win_logp, policy_rej_logp, ref_win_logp, ref_rej_logp, beta = get_beta_and_logps(
                data_dict, model, self.args, is_llava15=False)

            alpha = getattr(self.args, "dpo_alpha", 0.0)
            losses, chosen_rewards, rejected_rewards, r_l_hat, eta = dpo_loss(
                policy_win_logp, policy_rej_logp, ref_win_logp, ref_rej_logp,
                beta=beta, alpha=alpha)
            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            SFT_weight = float(os.environ.get('SFT_weight', 0.0))
            DPO_weight = float(os.environ.get('DPO_weight', 1.0))
            loss = DPO_weight * losses.mean() - SFT_weight * policy_win_logp.mean()

            t = 'train' if model.training else 'test'
            metrics = collect_preference_metrics(
                {}, t, chosen_rewards, rejected_rewards,
                policy_rej_logp, policy_win_logp,
                ref_rej_logp, ref_win_logp, reward_accuracies,
                r_l_hat, eta, gather_and_do_mean)
            accumulate_metrics(metrics)
            return loss
