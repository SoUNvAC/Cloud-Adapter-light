"""Training entry point for CloudSeg (512x512 CloudSEN12)."""
import argparse
import os
import sys
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def parse_args():
    parser = argparse.ArgumentParser(description='Train CloudSeg on CloudSEN12 (512x512).')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).resolve().parent / 'configs' / 'cloudseg_512.py'),
        help='Path to MMEngine config file.',
    )
    parser.add_argument(
        '--data-root',
        default=os.environ.get('CLOUDSEG_DATA_ROOT', ''),
        help='CloudSEN12 dataset root containing img_dir/ and ann_dir/.',
    )
    parser.add_argument(
        '--dinov3-repo',
        default=os.environ.get('DINOV3_REPO', ''),
        help='Path to official cloned DINOv3 repository.',
    )
    parser.add_argument(
        '--dinov3-weights',
        default=os.environ.get('DINOV3_WEIGHTS', ''),
        help='Path to converted native DINOv3-L/16 .pth checkpoint.',
    )
    parser.add_argument(
        '--work-dir',
        default=Path(__file__).resolve().parent / 'work_dirs' / 'cloudseg_512',
        help='Output work directory.',
    )
    parser.add_argument('--seed', type=int, default=50601, help='Random seed (default: 50601).')
    parser.add_argument('--max-iters', type=int, default=40000, help='Total training iterations.')
    parser.add_argument('--batch-size', type=int, default=2, help='Per-GPU batch size.')
    parser.add_argument('--val-interval', type=int, default=10000, help='Validation & checkpoint interval.')
    parser.add_argument('--num-workers', type=int, default=2, help='DataLoader workers for training.')
    parser.add_argument('--train-ann-file', default='', help='Optional train image list file.')
    parser.add_argument('--val-ann-file', default='', help='Optional val image list file.')
    parser.add_argument(
        '--checkpoint-blocks',
        action='store_true',
        help='Enable gradient checkpointing inside frozen DINOv3 blocks to lower VRAM.',
    )
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint in --work-dir.')
    return parser.parse_args()


def _validate_paths(data_root: Path, dinov3_repo: Path, dinov3_weights: Path):
    if not data_root.is_dir():
        raise FileNotFoundError(
            f'Dataset directory not found: {data_root}\n'
            'Expected structure: <data-root>/img_dir/{train,val,test} and <data-root>/ann_dir/{train,val,test}'
        )
    for split_dir in ('img_dir/train', 'ann_dir/train', 'img_dir/val', 'ann_dir/val'):
        if not (data_root / split_dir).is_dir():
            raise FileNotFoundError(f'Missing CloudSEN12 subdirectory: {data_root / split_dir}')
    if not (dinov3_repo / 'dinov3' / 'hub' / 'backbones.py').is_file():
        raise FileNotFoundError(
            f'DINOv3 repository not found: {dinov3_repo}\n'
            'Place the official DINOv3 source under third_party/dinov3. See README.md.'
        )
    if not dinov3_weights.is_file():
        raise FileNotFoundError(
            f'DINOv3-L/16 weights not found: {dinov3_weights}\n'
            'See README.md or run scripts/convert_hf_dinov3.py if converting from HuggingFace safetensors.'
        )


def main():
    root_dir = Path(__file__).resolve().parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    args = parse_args()
    register_all_modules()

    cfg = Config.fromfile(args.config)
    data_root = Path(args.data_root or cfg.data_root).resolve()
    dinov3_repo = Path(args.dinov3_repo or cfg.dinov3_repo).resolve()
    dinov3_weights = Path(args.dinov3_weights or cfg.dinov3_weights).resolve()
    _validate_paths(data_root, dinov3_repo, dinov3_weights)

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg.work_dir = str(work_dir)
    cfg.resume = bool(args.resume)
    cfg.randomness.seed = args.seed
    cfg.model.backbone.repo = str(dinov3_repo)
    cfg.model.backbone.weights = str(dinov3_weights)
    cfg.model.backbone.checkpoint_blocks = bool(args.checkpoint_blocks)

    cfg.train_dataloader.batch_size = args.batch_size
    cfg.train_dataloader.num_workers = args.num_workers
    cfg.train_dataloader.persistent_workers = args.num_workers > 0
    cfg.train_dataloader.dataset.data_root = str(data_root)
    cfg.val_dataloader.dataset.data_root = str(data_root)
    cfg.test_dataloader.dataset.data_root = str(data_root)

    if args.train_ann_file:
        cfg.train_dataloader.dataset.ann_file = str(Path(args.train_ann_file).resolve())
    if args.val_ann_file:
        cfg.val_dataloader.dataset.ann_file = str(Path(args.val_ann_file).resolve())

    cfg.train_cfg.max_iters = args.max_iters
    cfg.train_cfg.val_interval = min(args.val_interval, args.max_iters)
    cfg.default_hooks.checkpoint.interval = min(args.val_interval, args.max_iters)
    for sched in cfg.param_scheduler:
        if sched.get('type') == 'PolyLR':
            sched['end'] = args.max_iters

    cfg.dump(str(work_dir / 'resolved_config.py'))
    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == '__main__':
    main()
