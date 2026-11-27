"""
Muffin (BEiT3) evaluation inference script (general VQA).
Based on official Muffin muffin_vqa.py implementation.
"""
import argparse
import torch
import os
import json
from tqdm import tqdm
import base64
import io
import math

from PIL import Image
from transformers import AutoTokenizer, AutoConfig, StoppingCriteria

from muffin.model.muffin import Beit3LlavaLlamaForCausalLM
from muffin.model.utils import build_transform
from muffin.conversation import conv_templates
from llava.utils import disable_torch_init

DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"


def patch_config(config):
    cfg = AutoConfig.from_pretrained(config)
    if not hasattr(cfg, "mm_vision_tower"):
        patch_dict = {"use_mm_proj": True, "mm_vision_tower": "openai/clip-vit-large-patch14", "mm_hidden_size": 1024}
        for k, v in patch_dict.items():
            setattr(cfg, k, v)
        cfg.save_pretrained(config)


def expand_question_into_multimodal(question_text, image_token_len):
    if '<image>' in question_text:
        question_text = question_text.replace('<image>', '')
    question_text = question_text + '\n' + DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_PATCH_TOKEN * image_token_len + DEFAULT_IM_END_TOKEN
    return question_text


def wrap_question_with_default_conv(question_text, image_token_len):
    question_text = expand_question_into_multimodal(question_text, image_token_len)
    conv = conv_templates['default'].copy()
    conv.messages = []
    conv.sep = '\n###'
    conv.append_message(conv.roles[0], question_text)
    return conv.get_prompt()


class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_size):
        self.keywords = keywords
        self.tokenizer = tokenizer
        self.input_size = input_size

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for o in output_ids:
            o = self.tokenizer.decode(o[self.input_size:], skip_special_tokens=True)
            if all([keyword not in o for keyword in self.keywords]):
                return False
        return True


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def init_muffin(model_path):
    disable_torch_init()
    model_path = os.path.expanduser(model_path)
    print(f'Load muffin model and tokenizer from {model_path}')

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    patch_config(model_path)
    model = Beit3LlavaLlamaForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16).cuda()

    image_processor = build_transform(
        is_train=False, input_size=model.model.vision_tower.args.img_size)

    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)

    vision_tower = model.model.vision_tower
    vision_tower.to(device='cuda', dtype=torch.float16)

    vision_config = model.model.vision_config
    vision_config.im_patch_token = tokenizer.convert_tokens_to_ids([DEFAULT_IMAGE_PATCH_TOKEN])[0]
    vision_config.use_im_start_end = mm_use_im_start_end
    if mm_use_im_start_end:
        vision_config.im_start_token, vision_config.im_end_token = tokenizer.convert_tokens_to_ids(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN])

    image_token_len = model.model.config.num_query
    model.eval()
    return model, image_processor, image_token_len, tokenizer


def eval_model(args):
    model, image_processor, image_token_len, tokenizer = init_muffin(args.model_path)

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    question_idx = 0

    keywords = ['###']

    with torch.inference_mode():
        for line in tqdm(questions):
            qs = line["question"]
            if 'image' in line:
                image_bytes = base64.b64decode(line["image"])
                image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            elif 'image_path' in line:
                image = Image.open(line['image_path']).convert('RGB')
            else:
                raise NotImplementedError("No image field found")

            prompt = wrap_question_with_default_conv(qs, image_token_len)
            input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
            input_size = input_ids.shape[-1]
            stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_size)
            image_tensor = image_processor(image).unsqueeze(0).half().cuda()

            output = model.generate(
                input_ids=input_ids,
                images=image_tensor,
                temperature=0.7,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                output_scores=True,
                return_dict_in_generate=True,
                stopping_criteria=[stopping_criteria],
                repetition_penalty=1.1,
                use_cache=True,
            )

            response = tokenizer.decode(output.sequences[0][input_size:], skip_special_tokens=True)
            if '###' in response:
                response = response[:response.index('###')]
            response = response.strip()

            ans_file.write(json.dumps({
                "question_id": question_idx,
                "image_id": line.get('image_id', line.get('image_url', '')),
                "prompt": qs,
                "text": response,
                "model_id": "muffin-beit3",
            }) + "\n")
            ans_file.flush()
            question_idx += 1
    ans_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num_beams", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    eval_model(args)
