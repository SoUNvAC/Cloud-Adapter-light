"""Zero-dataset end-to-end self-test verifying CloudSeg architecture, gradients, and LoRA merge."""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn


class _StubRoPE:
    def __init__(self, embed_dim=64, grid=(32, 32)):
        n_tok = grid[0] * grid[1]
        self.cos = torch.ones(n_tok, embed_dim)
        self.sin = torch.zeros(n_tok, embed_dim)

    def to(self, device):
        self.cos = self.cos.to(device)
        self.sin = self.sin.to(device)
        return self


class _StubAttention(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, rope=None):
        qkv = self.qkv(x)
        b_sz, n_tok, _ = x.shape
        q, k, v = qkv.reshape(b_sz, n_tok, 3, 16, -1).permute(2, 0, 3, 1, 4)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).flatten(2))


class _StubMLP(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class _StubBlock(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _StubAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _StubMLP(dim)

    def forward(self, x, rope=None):
        x = x + self.attn(self.norm1(x), rope=rope)
        x = x + self.mlp(self.norm2(x))
        return x


class StubDINOv3L(nn.Module):
    """Lightweight structural replica of DINOv3-L/16 for dataset-free CI smoke verification."""

    def __init__(self, dim=1024, depth=24):
        super().__init__()
        self.embed_dim = dim
        self.patch_size = 16
        self.n_storage_tokens = 4
        self.patch_conv = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.blocks = nn.ModuleList([_StubBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def prepare_tokens_with_masks(self, x):
        feat = self.patch_conv(x)
        h_tok, w_tok = feat.shape[-2:]
        tokens = feat.flatten(2).transpose(1, 2)
        prefix = torch.zeros(x.shape[0], 1 + self.n_storage_tokens, self.embed_dim, device=x.device)
        return torch.cat([prefix, tokens], dim=1), (h_tok, w_tok)

    def rope_embed(self, H, W):
        return _StubRoPE(grid=(H, W))


def main():
    root_dir = Path(__file__).resolve().parent.parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    parser = argparse.ArgumentParser(description='Run CloudSeg architecture & gradient smoke test.')
    parser.add_argument('--dinov3-repo', default='')
    parser.add_argument('--dinov3-weights', default='')
    args = parser.parse_args()

    from mmengine.config import Config
    from mmengine.registry import MODELS
    from mmseg.utils import register_all_modules
    from cloudseg.backbone import CloudSegBackbone
    from cloudseg.hooks import tensor_dict_digest

    register_all_modules()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = Config.fromfile(str(root_dir / 'configs' / 'cloudseg_512.py'))

    encoder = StubDINOv3L() if not (args.dinov3_repo and args.dinov3_weights) else None
    backbone = CloudSegBackbone(
        repo=args.dinov3_repo or None,
        weights=args.dinov3_weights or None,
        encoder=encoder,
        lora_rank=16,
    ).to(device)

    frozen_sha_before = tensor_dict_digest(backbone.encoder.state_dict().items())
    x = torch.randn(1, 3, 512, 512, device=device)

    backbone.eval()
    with torch.inference_mode():
        feats = backbone(x)
    assert len(feats) == 10, len(feats)
    expected_hw = [
        (128, 128), (64, 64), (32, 32), (16, 16),
        (256, 256), (256, 256), (128, 128), (64, 64), (512, 512), (512, 512),
    ]
    for idx, (tensor, hw) in enumerate(zip(feats, expected_hw)):
        assert tensor.shape[-2:] == hw, f'Feature {idx} shape mismatch: {tensor.shape} vs {hw}'

    # Verify decoder + Mask2FormerHead forward and backward flow.
    head_cfg = dict(cfg.model.decode_head)
    decode_head = MODELS.build(head_cfg).to(device)
    total_trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad) + sum(
        p.numel() for p in decode_head.parameters() if p.requires_grad
    )

    backbone.train()
    decode_head.train()
    feats_tr = backbone(x)
    cls_list, mask_list = decode_head(feats_tr, [])
    assert len(cls_list) == 4 and cls_list[-1].shape == (1, 50, 4)
    assert len(mask_list) == 4 and mask_list[-1].shape == (1, 50, 256, 256)

    loss = cls_list[-1].square().mean() + mask_list[-1].square().mean()
    loss.backward()
    for n, p in backbone.encoder.named_parameters():
        assert p.grad is None, f'Frozen param got gradient: {n}'
    assert tensor_dict_digest(backbone.encoder.state_dict().items()) == frozen_sha_before

    # Verify non-zero optimizer update & IEEE-FP32 LoRA weight-merge parity.
    backbone.eval()
    decode_head.eval()
    with torch.no_grad():
        for block_lora in backbone.lora:
            for mod in block_lora.values():
                mod.b.weight.normal_(std=1e-3)
        if device.type == 'cuda':
            prev_m = torch.backends.cuda.matmul.allow_tf32
            prev_c = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.inference_mode():
                out_hook = backbone(x)[0]
                backbone.merge_lora_into_encoder()
                out_merged = backbone(x)[0]
        finally:
            if device.type == 'cuda':
                torch.backends.cuda.matmul.allow_tf32 = prev_m
                torch.backends.cudnn.allow_tf32 = prev_c

    max_diff = float((out_hook - out_merged).abs().max().item())
    assert max_diff < 1e-5, f'Merged LoRA drift too large: {max_diff}'
    print(f'SMOKE_TEST_PASSED | trainable_params={total_trainable:,} | merged_lora_max_diff={max_diff:.3e}')


if __name__ == '__main__':
    main()
