"""Exact per-class IoU and CloudSEN12 509x509 core-region evaluation metrics."""
import copy
import torch
from mmseg.evaluation.metrics import IoUMetric
from mmseg.registry import METRICS


@METRICS.register_module()
class ExactCloudIoUMetric(IoUMetric):
    """Computes exact dataset-wide IoU, FP, and FN per class."""

    def compute_metrics(self, results):
        metrics = super().compute_metrics(results)
        totals = [torch.stack(list(values)).sum(0).double() for values in zip(*results)]
        intersect, union, pred, label = totals
        for i, name in enumerate(('surface', 'cloud', 'shadow')):
            metrics[f'IoU_{name}'] = float(100.0 * intersect[i] / union[i])
            metrics[f'FN_{name}'] = int(label[i] - intersect[i])
            metrics[f'FP_{name}'] = int(pred[i] - intersect[i])
        metrics['mIoU_exact'] = float((100.0 * intersect / union).mean())
        return metrics


@METRICS.register_module()
class CoreCloudIoUMetric(ExactCloudIoUMetric):
    """Crops predictions and ground-truth maps to the valid [1:510, 1:510] 509x509 CloudSEN12 core."""

    def process(self, data_batch, data_samples):
        samples = copy.deepcopy(data_samples)
        for sample in samples:
            for key in ('gt_sem_seg', 'pred_sem_seg'):
                sample[key]['data'] = sample[key]['data'][..., 1:510, 1:510]
        super().process(data_batch, samples)
