"""Standalone CloudSeg evaluation script (509x509 CloudSEN12 core + LoRA-merge parity & latency)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate trained CloudSeg checkpoint on CloudSEN12.')
    parser.add_argument(
        '--checkpoint',
        default=Path(__file__).resolve().parent / 'work_dirs' / 'cloudseg_512' / 'iter_40000.pth',
        help='Path to trained checkpoint (.pth).',
    )
    parser.add_argument(
        '--config',
        default='',
        help='Optional config path. Uses checkpoint metadata config if omitted.',
    )
    parser.add_argument(
        '--data-root',
        default=os.environ.get('CLOUDSEG_DATA_ROOT', ''),
        help='CloudSEN12 dataset root containing img_dir/ and ann_dir/.',
    )
    parser.add_argument(
        '--dinov3-repo',
        default=os.environ.get('DINOV3_REPO', ''),
        help='Optional override for DINOv3 repo directory.',
    )
    parser.add_argument(
        '--dinov3-weights',
        default=os.environ.get('DINOV3_WEIGHTS', ''),
        help='Optional override for DINOv3-L/16 weights.',
    )
    parser.add_argument('--split', choices=('val', 'test'), default='val', help='Dataset split to evaluate.')
    parser.add_argument('--ann-file', default='', help='Optional split file listing filenames.')
    parser.add_argument('--merge-lora', action='store_true', help='Fold LoRA adapters and verify IEEE-FP32 parity.')
    parser.add_argument('--bench-latency', action='store_true', help='Benchmark P50/P95 single-image latency.')
    parser.add_argument('--out-dir', default='', help='Directory to write EVAL_RESULT.json.')
    return parser.parse_args()


def _collect_pairs(data_root: Path, split: str, ann_file: str):
    img_dir = data_root / 'img_dir' / split
    ann_dir = data_root / 'ann_dir' / split
    if ann_file:
        stems = [line.strip().removesuffix('.png') for line in Path(ann_file).read_text().splitlines() if line.strip()]
        pairs = [(img_dir / f'{s}.png', ann_dir / f'{s}.png') for s in stems]
    else:
        img_paths = sorted(img_dir.glob('*.png'))
        pairs = [(p, ann_dir / p.name) for p in img_paths]
    if not pairs:
        raise FileNotFoundError(f'No PNG samples found in {img_dir}')
    for img_p, ann_p in pairs:
        if not img_p.is_file() or not ann_p.is_file():
            raise FileNotFoundError(f'Missing image/annotation pair: {img_p} / {ann_p}')
    return pairs


def _preprocess(img_path: Path, device: torch.device):
    arr = np.array(Image.open(img_path).convert('RGB'), dtype=np.float32)
    if arr.shape[:2] != (512, 512):
        arr = np.array(Image.fromarray(arr.astype(np.uint8)).resize((512, 512), Image.BILINEAR), dtype=np.float32)
    bgr = arr[:, :, ::-1].copy()
    tensor = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = tensor.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = tensor.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    return (tensor - mean) / std


def _load_gt_core(ann_path: Path):
    raw = np.array(Image.open(ann_path))
    if raw.shape != (512, 512):
        raw = np.array(Image.fromarray(raw).resize((512, 512), Image.NEAREST))
    mapped = np.full_like(raw, 255, dtype=np.int64)
    mapped[raw == 0] = 0
    mapped[(raw == 1) | (raw == 2)] = 1
    mapped[raw == 3] = 2
    return mapped[1:510, 1:510]


@torch.inference_mode()
def main():
    root_dir = Path(__file__).resolve().parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    args = parse_args()
    register_all_modules()

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f'Trained checkpoint not found: {ckpt_path}\n'
            'Run train.py first or set --checkpoint in the IDE run configuration.'
        )
    state = torch.load(ckpt_path, map_location='cpu')
    if args.config:
        cfg = Config.fromfile(args.config)
    elif isinstance(state.get('meta'), dict) and 'cfg' in state['meta']:
        cfg = Config.fromstring(state['meta']['cfg'], file_format='.py')
    else:
        cfg = Config.fromfile(str(root_dir / 'configs' / 'cloudseg_512.py'))

    if args.dinov3_repo:
        cfg.model.backbone.repo = str(Path(args.dinov3_repo).resolve())
    if args.dinov3_weights:
        cfg.model.backbone.weights = str(Path(args.dinov3_weights).resolve())

    data_root = Path(args.data_root or cfg.get('data_root', '')).resolve()
    pairs = _collect_pairs(data_root, args.split, args.ann_file)

    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / f'eval_{args.split}'
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(out_dir / '_runner_work')
    cfg.custom_hooks = []
    cfg.load_from = None
    cfg.resume = False

    runner = Runner.from_cfg(cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = runner.model.to(device).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    model.requires_grad_(False)

    meta = [dict(ori_shape=(512, 512), img_shape=(512, 512), pad_shape=(512, 512), padding_size=[0, 0, 0, 0])]

    def infer_probs(x_in):
        logits = model.encode_decode(x_in, meta).float()
        logits = F.interpolate(logits, size=(512, 512), mode='bilinear', align_corners=False)[:, :, 1:510, 1:510]
        return logits / logits.sum(dim=1, keepdim=True).clamp_min(1e-9)

    merge_report = None
    if args.merge_lora:
        sample_x = _preprocess(pairs[0][0], device)
        prev_m = torch.backends.cuda.matmul.allow_tf32 if device.type == 'cuda' else False
        prev_c = torch.backends.cudnn.allow_tf32 if device.type == 'cuda' else False
        if device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            q_hook = infer_probs(sample_x)
            model.backbone.merge_lora_into_encoder()
            q_merged = infer_probs(sample_x)
        finally:
            if device.type == 'cuda':
                torch.backends.cuda.matmul.allow_tf32 = prev_m
                torch.backends.cudnn.allow_tf32 = prev_c
        max_abs_diff = float((q_hook - q_merged).abs().max().item())
        argmax_eq = bool(torch.equal(q_hook.argmax(1), q_merged.argmax(1)))
        assert max_abs_diff < 1e-5, f'Merged LoRA numerical drift exceeded 1e-5: {max_abs_diff}'
        merge_report = {
            'lora_merged': True,
            'max_abs_prob_diff': max_abs_diff,
            'argmax_identical': argmax_eq,
        }

    conf = np.zeros((3, 3), dtype=np.int64)
    no_sh_fp = 0
    for img_p, ann_p in pairs:
        x_in = _preprocess(img_p, device)
        pred = infer_probs(x_in).argmax(dim=1).squeeze(0).cpu().numpy()
        gt = _load_gt_core(ann_p)
        valid = gt < 3
        c_idx = gt[valid] * 3 + pred[valid]
        conf += np.bincount(c_idx, minlength=9).reshape(3, 3)
        if np.sum(gt == 2) == 0:
            no_sh_fp += int(np.sum((pred[valid] == 2) & (gt[valid] != 2)))

    inter = np.diag(conf).astype(np.float64)
    union = (conf.sum(axis=1) + conf.sum(axis=0) - inter).astype(np.float64)
    iou = (100.0 * inter / np.maximum(union, 1.0)).tolist()
    tp = float(conf[2, 2])
    sh_prec = 100.0 * tp / max(float(conf[:, 2].sum()), 1.0)
    sh_rec = 100.0 * tp / max(float(conf[2, :].sum()), 1.0)

    result = {
        'split': args.split,
        'num_images': len(pairs),
        'iou': {'surface': iou[0], 'cloud': iou[1], 'shadow': iou[2]},
        'mIoU': float(np.mean(iou)),
        'shadow_precision': sh_prec,
        'shadow_recall': sh_rec,
        'shadow_FP': int(conf[0, 2] + conf[1, 2]),
        'shadow_FN': int(conf[2, 0] + conf[2, 1]),
        'no_shadow_image_FP': no_sh_fp,
        'confusion': conf.tolist(),
    }
    if merge_report is not None:
        result['lora_merge_verification'] = merge_report

    if args.bench_latency:
        bench_x = _preprocess(pairs[0][0], device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(20):
            infer_probs(bench_x)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            infer_probs(bench_x)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        result['latency'] = {
            'p50_ms': float(np.median(times_ms)),
            'p95_ms': float(np.quantile(times_ms, 0.95)),
            'mean_ms': float(np.mean(times_ms)),
            'peak_allocated_MiB': (
                float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == 'cuda' else 0.0
            ),
        }

    out_file = out_dir / 'EVAL_RESULT.json'
    out_file.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
