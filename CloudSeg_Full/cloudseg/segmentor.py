"""CloudSeg Mask2Former segmentor using pure Hungarian + PointRend supervision."""
from mmseg.models.segmentors import EncoderDecoder
from mmseg.registry import MODELS


@MODELS.register_module()
class CloudSegSegmentor(EncoderDecoder):
    """EncoderDecoder wrapper for CloudSeg with clean Mask2Former loss."""
