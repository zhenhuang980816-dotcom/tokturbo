Vendored from https://github.com/FoundationVision/LlamaGen at commit ce98ec41803a74a90ce68c40ababa9eaeffeb4ec
(MIT License, see LICENSE): `autoregressive/models/gpt.py`, `tokenizer/tokenizer_image/vq_model.py` and
`utils/drop_path.py`. The only change against upstream: `gpt.py` imports `DropPath` from the local `drop_path.py`
instead of `utils.drop_path`.
