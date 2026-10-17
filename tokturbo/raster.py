# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""LlamaGen class-conditional raster models with the VQ-16 tokenizer (codebook of V = 16384 entries, one token per
16 x 16 pixels), vendored unchanged in tokturbo/third_party/llamagen. GPT-L-256 is the raster prior at 256 x 256
pixels (16 x 16 tokens) and GPT-XL the one at 384 x 384 pixels (24 x 24 tokens). The class label 1000 drops the
condition (the unconditional prior of classifier-free guidance)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .third_party.llamagen.gpt import GPT_models
from .third_party.llamagen.vq_model import VQ_models

IMAGE_SIZE = 384
LATENT = IMAGE_SIZE // 16  # 24
N_TOKENS = LATENT * LATENT  # 576
V = 16384
NUM_CLASSES = 1000
NULL_CLASS = NUM_CLASSES  # label of the dropped condition, i.e. the unconditional prior
WEIGHTS = {"GPT-XL": "c2i_XL_384.pt", "GPT-L-256": "c2i_L_256.pt", "VQ-16": "vq_ds16_c2i.pt"}


def set_numerics():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)


def _state_dict(path):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # the official checkpoints, checked against their SHA-256 by run/00_setup.sh
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt["model"] if "model" in ckpt else ckpt.get("module", ckpt.get("state_dict", ckpt))


def load_gpt(name, weights_dir, device="cuda", dtype=torch.float32):
    """LlamaGen c2i model. Names ending in -256 are the 256 x 256 checkpoints (16 x 16 tokens)."""
    arch, n = (name[:-4], 256) if name.endswith("-256") else (name, N_TOKENS)
    model = GPT_models[arch](vocab_size=V, block_size=n, num_classes=NUM_CLASSES, cls_token_num=1,
                             model_type="c2i")
    weight = _state_dict(Path(weights_dir) / WEIGHTS[name])
    weight.pop("freqs_cis", None)  # RoPE table saved in some checkpoints; the model builds its own
    missing, unexpected = model.load_state_dict(weight, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch for {name}: missing {missing}, unexpected {unexpected}")
    model = model.to(device=device, dtype=dtype).eval()
    return model


def load_vq(weights_dir, device="cuda"):
    vq = VQ_models["VQ-16"](codebook_size=V, codebook_embed_dim=8)
    vq.load_state_dict(_state_dict(Path(weights_dir) / WEIGHTS["VQ-16"]))
    return vq.to(device).eval()


def center_crop_arr(pil_image, image_size=IMAGE_SIZE):
    """ADM center crop (the preprocessing of LlamaGen's ImageNet pipeline)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    y, x = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return arr[y:y + image_size, x:x + image_size]


def load_image(path):
    return center_crop_arr(Image.open(path).convert("RGB"))


def _to_input(imgs_u8, device):
    x = torch.as_tensor(np.asarray(imgs_u8), device=device).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0


@torch.no_grad()
def encode(vq, imgs_u8):
    """uint8 images (B, S, S, 3) -> token indices (B, (S/16)^2) in raster order (row-major over the token grid)."""
    dev = next(vq.parameters()).device
    _, _, (_, _, idx) = vq.encode(_to_input(imgs_u8, dev))
    return idx.view(len(imgs_u8), -1)


@torch.no_grad()
def decode(vq, tokens):
    """token indices (B, g * g) -> uint8 images (B, 16 g, 16 g, 3) on the CPU (g = 24 at 384 px, 16 at 256 px)."""
    dev = next(vq.parameters()).device
    tok = torch.as_tensor(tokens, device=dev, dtype=torch.long)
    g = int(round(tok.shape[1] ** 0.5))
    img = vq.decode_code(tok, [tok.shape[0], 8, g, g])
    img = ((img.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return img.permute(0, 2, 3, 1).cpu().numpy()


def clear_caches(model):
    for b in model.layers:
        b.attention.kv_cache = None


@torch.no_grad()
def teacher_logits(model, tokens, classes):
    """Logits (B, n, V) float32 on the model's device. Row t predicts token t given the class and the tokens < t."""
    clear_caches(model)
    dev = next(model.parameters()).device
    tok = torch.as_tensor(tokens, device=dev, dtype=torch.long)
    cls = torch.as_tensor(classes, device=dev, dtype=torch.long)
    n = tok.shape[1]
    logits, _ = model(tok[:, : n - 1], cls, input_pos=torch.arange(0, n, device=dev))
    assert logits.shape == (tok.shape[0], n, V), logits.shape
    return logits.float()
