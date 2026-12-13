"""Optimizer wrapper constructor excluding frozen DINOv3-L parameters."""
from mmengine.optim import DefaultOptimWrapperConstructor
from mmengine.registry import OPTIM_WRAPPER_CONSTRUCTORS


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class TrainableOnlyOptimWrapperConstructor(DefaultOptimWrapperConstructor):
    """Drops optimizer parameter groups that contain no trainable parameters."""

    def __call__(self, model):
        model.train()
        wrapper = super().__call__(model)
        wrapper.optimizer.param_groups[:] = [
            group
            for group in wrapper.optimizer.param_groups
            if any(p.requires_grad for p in group['params'])
        ]
        return wrapper
