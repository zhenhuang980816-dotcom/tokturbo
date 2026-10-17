# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Image quality metrics: PSNR, LPIPS with the AlexNet backbone (lpips package), DISTS (piq package) and the cosine
similarity of CLIP ViT-B/32 image embeddings, all computed in RGB at the test resolution against the original crop."""
import numpy as np
import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def psnr(ref_u8, out_u8):
    d = (np.asarray(ref_u8, np.float64) - np.asarray(out_u8, np.float64)) ** 2
    mse = d.reshape(len(d), -1).mean(1)
    return 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))


class Metrics:
    def __init__(self, device, clip_dir):
        import lpips
        import piq
        from transformers import CLIPModel
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.lpips_name = "lpips-alex"
        self.dists = piq.DISTS(reduction="none").to(device).eval()
        self.clip = CLIPModel.from_pretrained(clip_dir).to(device).eval()
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    def _t(self, u8):
        return torch.as_tensor(np.asarray(u8), device=self.device).permute(0, 3, 1, 2).float() / 255.0

    @torch.no_grad()
    def _clip_emb(self, x01):
        x = F.interpolate(x01, size=224, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        out = self.clip.vision_model(pixel_values=(x - self.mean) / self.std)
        return F.normalize(self.clip.visual_projection(out.pooler_output), dim=-1)

    @torch.no_grad()
    def __call__(self, ref_u8, out_u8):
        a, b = self._t(ref_u8), self._t(out_u8)
        return {"psnr": psnr(ref_u8, out_u8),
                "lpips": self.lpips(a * 2 - 1, b * 2 - 1).flatten().cpu().numpy(),
                "dists": self.dists(a, b).flatten().cpu().numpy(),
                "clip": (self._clip_emb(a) * self._clip_emb(b)).sum(-1).cpu().numpy()}
