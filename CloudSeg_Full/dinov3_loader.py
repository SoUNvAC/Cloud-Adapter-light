"""Load the official DINOv3 ViT-L backbone for CloudSeg."""

import sys
from pathlib import Path

import torch


def build_dinov3_encoder(repo):
    repo_path = Path(repo).resolve()
    if not (repo_path / 'dinov3' / 'hub' / 'backbones.py').is_file():
        raise FileNotFoundError(f'DINOv3 source not found: {repo_path}. See README.md.')
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    from dinov3.hub.backbones import dinov3_vitl16

    if torch.__version__.split('+', 1)[0] != '2.1.0':
        return dinov3_vitl16(pretrained=False)

    # DINOv3 sets this option when importing its ViT. CloudSeg uses eager mode,
    # and the PyTorch 2.1 wheels required by MMCV predate the option.
    config = torch._dynamo.config
    key = 'accumulated_cache_size_limit'
    config._allowed_keys.add(key)
    try:
        return dinov3_vitl16(pretrained=False)
    finally:
        config._allowed_keys.remove(key)
        config._config.pop(key, None)
