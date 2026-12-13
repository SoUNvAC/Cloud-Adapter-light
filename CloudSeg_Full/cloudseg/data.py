"""CloudSEN12 dataset definition and sun-synchronous photometric/geometric augmentations."""
import numpy as np
from mmcv.transforms import BaseTransform
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS, TRANSFORMS


@DATASETS.register_module()
class CloudSEN12Dataset(BaseSegDataset):
    """Three-class CloudSEN12 dataset: 0=surface_visible, 1=cloud (thick+thin merged), 2=shadow."""

    METAINFO = dict(
        classes=('surface_visible', 'cloud', 'shadow'),
        palette=[[80, 130, 70], [245, 245, 245], [70, 70, 70]],
    )

    def __init__(self, **kwargs):
        super().__init__(img_suffix='.png', seg_map_suffix='.png', reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        rows = super().load_data_list()
        for row in rows:
            row['label_map'] = {0: 0, 1: 1, 2: 1, 3: 2}
        return rows


@TRANSFORMS.register_module()
class RandomHVFlip(BaseTransform):
    """Independent horizontal & vertical flips (sun-synchronous valid symmetries; no 90/270 deg rot)."""

    def transform(self, results):
        hflip = bool(np.random.randint(0, 2))
        vflip = bool(np.random.randint(0, 2))
        img = results['img']
        if hflip:
            img = np.fliplr(img)
        if vflip:
            img = np.flipud(img)
        results['img'] = np.ascontiguousarray(img)
        if 'gt_seg_map' in results:
            seg = results['gt_seg_map']
            if hflip:
                seg = np.fliplr(seg)
            if vflip:
                seg = np.flipud(seg)
            results['gt_seg_map'] = np.ascontiguousarray(seg)
        return results


@TRANSFORMS.register_module()
class LinearExposureAug(BaseTransform):
    """Shared linear exposure gain U(0.8, 1.2) preserving color ratios across RGB channels."""

    def __init__(self, low=0.8, high=1.2):
        self.low = float(low)
        self.high = float(high)

    def transform(self, results):
        gain = np.random.uniform(self.low, self.high)
        image = results['img'].astype(np.float32)
        results['img'] = np.clip(image * gain, 0, 255)
        return results
