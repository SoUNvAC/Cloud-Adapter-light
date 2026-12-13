"""Convert HuggingFace DINOv3-L/16 model.safetensors into native DINOv3 .pth format."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch


def main():
    root_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description='Convert HF DINOv3-L/16 safetensors to native .pth.')
    parser.add_argument('--source', default=root_dir / 'weights' / 'model.safetensors',
                        help='Path to HF model.safetensors.')
    parser.add_argument('--destination',
                        default=root_dir / 'weights' / 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
                        help='Output native .pth path.')
    parser.add_argument('--dinov3-repo', default=root_dir / 'third_party' / 'dinov3',
                        help='Path to official DINOv3 source directory.')
    args = parser.parse_args()

    if not Path(args.source).is_file():
        raise FileNotFoundError(f'Hugging Face weights not found: {args.source}')
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    from dinov3_loader import build_dinov3_encoder

    model = build_dinov3_encoder(args.dinov3_repo)
    raw = Path(args.source).read_bytes()
    length = struct.unpack('<Q', raw[:8])[0]
    header = json.loads(raw[8 : 8 + length])
    hf = {}
    for key, entry in header.items():
        if key == '__metadata__':
            continue
        assert entry['dtype'] == 'F32', (key, entry['dtype'])
        begin, end = entry['data_offsets']
        hf[key] = (
            torch.frombuffer(bytearray(raw[8 + length + begin : 8 + length + end]), dtype=torch.float32)
            .reshape(entry['shape'])
            .clone()
        )

    expected = model.state_dict()
    converted, used = {}, set()

    def take(name):
        assert name not in used, name
        used.add(name)
        return hf[name]

    for native, source in {
        'cls_token': 'embeddings.cls_token',
        'mask_token': 'embeddings.mask_token',
        'storage_tokens': 'embeddings.register_tokens',
        'patch_embed.proj.weight': 'embeddings.patch_embeddings.weight',
        'patch_embed.proj.bias': 'embeddings.patch_embeddings.bias',
        'norm.weight': 'norm.weight',
        'norm.bias': 'norm.bias',
    }.items():
        value = take(source)
        converted[native] = value.squeeze(1) if native == 'mask_token' else value

    for i in range(24):
        n, h = f'blocks.{i}.', f'layer.{i}.'
        converted[n + 'attn.qkv.weight'] = torch.cat(
            [take(h + f'attention.{part}_proj.weight') for part in ('q', 'k', 'v')]
        )
        q, v = take(h + 'attention.q_proj.bias'), take(h + 'attention.v_proj.bias')
        converted[n + 'attn.qkv.bias'] = torch.cat([q, torch.zeros_like(q), v])
        for native, source in {
            'attn.proj': 'attention.o_proj',
            'mlp.fc1': 'mlp.up_proj',
            'mlp.fc2': 'mlp.down_proj',
            'norm1': 'norm1',
            'norm2': 'norm2',
        }.items():
            for suffix in ('weight', 'bias'):
                converted[n + native + '.' + suffix] = take(h + source + '.' + suffix)
        for j in (1, 2):
            converted[n + f'ls{j}.gamma'] = take(h + f'layer_scale{j}.lambda1')

    assert used == set(hf), sorted(set(hf) - used)
    for name in set(expected) - set(converted):
        assert name == 'rope_embed.periods' or name.endswith('.attn.qkv.bias_mask'), name
        converted[name] = expected[name].clone()

    model.load_state_dict(converted, strict=True)
    dest = Path(args.destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, dest)
    receipt = {
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'native_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
        'parameters': sum(p.numel() for p in model.parameters()),
    }
    dest.with_suffix('.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
