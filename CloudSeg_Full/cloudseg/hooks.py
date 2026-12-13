"""Runtime audit hook verifying frozen DINOv3-L invariance and trainable updates."""
import hashlib
import json
import time
from pathlib import Path

import torch
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


def tensor_dict_digest(items):
    """Deterministic SHA-256 digest of (name, tensor) pairs."""
    sha = hashlib.sha256()
    for name, tensor in items:
        sha.update(name.encode())
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


@HOOKS.register_module()
class CloudSegAuditHook(Hook):
    """Verifies optimizer groups, frozen encoder integrity, and logs progress snapshots."""

    def before_train(self, runner):
        model = runner.model
        backbone = model.backbone
        active_ids = {id(p) for p in model.parameters() if p.requires_grad}
        groups = runner.optim_wrapper.optimizer.param_groups
        assert active_ids == {id(p) for g in groups for p in g['params']}
        for name, param in backbone.encoder.named_parameters():
            assert not param.requires_grad, f'Frozen encoder param is trainable: {name}'

        self.frozen_sha = tensor_dict_digest(backbone.encoder.state_dict().items())
        self.start_time = time.monotonic()

        summary = {
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'frozen_encoder_sha': self.frozen_sha,
            'batch_size': runner.cfg.train_dataloader.batch_size,
            'max_iters': runner.cfg.train_cfg.max_iters,
            'initial_lrs': sorted({g['initial_lr'] for g in groups}),
        }
        out_path = Path(runner.work_dir) / 'MODEL_AUDIT.json'
        out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        step = runner.iter + 1
        if step == 100 or step % 500 == 0:
            assert self.frozen_sha == tensor_dict_digest(
                runner.model.backbone.encoder.state_dict().items()
            ), 'Frozen encoder weights modified during training!'
            progress = {
                'step': step,
                'elapsed_seconds': time.monotonic() - self.start_time,
                'peak_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            }
            (Path(runner.work_dir) / 'PROGRESS.json').write_text(
                json.dumps(progress, indent=2), encoding='utf-8'
            )
