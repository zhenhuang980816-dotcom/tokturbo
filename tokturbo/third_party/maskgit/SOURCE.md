Vendored from https://github.com/valeoai/Maskgit-pytorch (Halton-MaskGIT) at commit
f61b0a1314717004dc7487531fd16a8bb71e1888 (MIT License, see LICENSE): `Network/transformer.py`, copied unchanged (the
file notes that parts follow NanoGPT and DiT). Used as the masked prior over LlamaGen VQ-16 tokens at 256 x 256 and
384 x 384 pixels (weights: Hugging Face `llvictorll/Halton-MaskGIT`, MIT, revision
b4f213da55030c94ef8bb96a32df549a2ddfaab5).

Configuration of the released class-to-image models (`Config/base_cls2img.yaml`): mask value 16384, register 1,
proj 1, codebook 16384, 1000 classes (label 1000 is unconditional). Sizes as (hidden dimension, depth, heads):
tiny (384, 6, 6), small (512, 12, 6), base (768, 12, 12), large (1024, 24, 16), with an MLP of 4 times the hidden
dimension (`Trainer/abstract_trainer.py`).
