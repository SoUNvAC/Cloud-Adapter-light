"""CloudSeg pixel decoder with semantic-gated fusion and High-Resolution Boundary Pyramid (HRPB)."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from mmdet.registry import MODELS as DET_MODELS
from mmdet.models.layers import MSDeformAttnPixelDecoder


class _InitRefPairedBoundary(nn.Module):
    """Reference module preserving exact DetailBoundary initialization geometry."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Conv2d(64, 16, 1)
        self.semantic = nn.Conv2d(128, 16, 1)
        self.center = nn.Sequential(nn.Conv2d(35, 16, 1), nn.GELU())
        self.angles = nn.Conv2d(16, 4, 1)
        nn.init.zeros_(self.angles.weight)
        nn.init.zeros_(self.angles.bias)
        self.pair = nn.Sequential(nn.Conv2d(54, 16, 1), nn.GELU(), nn.Conv2d(16, 16, 1), nn.GELU())
        self.score = nn.Conv2d(16, 1, 1)
        self.mix = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.GELU(), nn.Conv2d(32, 16, 1), nn.GELU())
        self.inject = nn.Conv2d(16, 128, 1, bias=False)
        nn.init.zeros_(self.inject.weight)


class DetailBoundary(nn.Module):
    """Half-resolution (256x256) boundary detail refinement module."""

    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(50001)
            ref = _InitRefPairedBoundary()
            self.detail = ref.detail
            self.semantic = ref.semantic
            self.center = ref.center
            self.mix = nn.Sequential(
                nn.Conv2d(16, 16, 3, padding=1, groups=16),
                nn.GELU(),
                nn.Conv2d(16, 16, 1),
                nn.GELU(),
            )
            self.inject = ref.inject
            with torch.no_grad():
                self.mix[0].weight.copy_(ref.mix[0].weight[:16])
                self.mix[0].bias.copy_(ref.mix[0].bias[:16])
                self.mix[2].weight.copy_(ref.mix[2].weight[:, :16])
                constant = F.gelu(ref.mix[0].bias[16:])
                self.mix[2].bias.copy_(ref.mix[2].bias + ref.mix[2].weight[:, 16:, 0, 0] @ constant)
        self.enabled = True

    def forward(self, coarse, detail, rgb):
        high = F.interpolate(coarse, size=detail.shape[-2:], mode='bilinear', align_corners=False)
        if not self.enabled:
            return high
        sem = F.interpolate(self.semantic(coarse), size=detail.shape[-2:], mode='bilinear', align_corners=False)
        z = self.center(torch.cat([self.detail(detail), sem, rgb], 1))
        return high + self.inject(self.mix(z))


class HighResBoundaryPyramid(nn.Module):
    """512->256 native stem + photometric cue pyramid and multi-scale 256^2 boundary refiner."""

    def __init__(self):
        super().__init__()
        self.full_encoder = nn.Sequential(
            nn.Conv2d(64 + 3 + 6, 48, 1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1, groups=48, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.half_proj = nn.Sequential(nn.Conv2d(64, 32, 1, bias=False), nn.GroupNorm(4, 32), nn.GELU())
        self.detail_proj = nn.Sequential(nn.Conv2d(64, 32, 1, bias=False), nn.GroupNorm(4, 32), nn.GELU())
        self.mask_proj = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU())
        self.fuse_256 = nn.Sequential(nn.Conv2d(192, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU())

        self.dw_d1 = nn.Conv2d(64, 64, 3, padding=1, dilation=1, groups=64, bias=False)
        self.dw_d3 = nn.Conv2d(64, 64, 3, padding=3, dilation=3, groups=64, bias=False)
        self.ms_pw = nn.Sequential(nn.GroupNorm(8, 64), nn.Conv2d(64, 64, 1), nn.GELU())
        self.sem_gate = nn.Sequential(
            nn.Conv2d(128, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 64, 1),
            nn.Sigmoid(),
        )

        self.inject = nn.Conv2d(64, 128, 1)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    @staticmethod
    @torch.no_grad()
    def _photometric_cues_512(rgb_512):
        lum = (rgb_512 * rgb_512.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1, keepdim=True)
        chrom = rgb_512[:, [0, 2]] / (rgb_512.sum(1, keepdim=True) + 0.03)
        bg5 = F.avg_pool2d(F.pad(lum, (2, 2, 2, 2), mode='replicate'), 5, 1)
        bg13 = F.avg_pool2d(F.pad(lum, (6, 6, 6, 6), mode='replicate'), 13, 1)
        lr5 = torch.log((lum + 0.01) / (bg5 + 0.01))
        lr13 = torch.log((lum + 0.01) / (bg13 + 0.01))
        p_lum = F.pad(lum, (1, 1, 1, 1), mode='replicate')
        gx = 0.5 * (p_lum[:, :, 1:-1, 2:] - p_lum[:, :, 1:-1, :-2])
        gy = 0.5 * (p_lum[:, :, 2:, 1:-1] - p_lum[:, :, :-2, 1:-1])
        grad_mag = torch.sqrt(gx.square() + gy.square() + 1e-8)
        return torch.cat([lum, chrom, lr5, lr13, grad_mag], dim=1)

    def forward(self, base_256, mask, detail_128, half_256, stem_512, rgb_512):
        cues_512 = self._photometric_cues_512(rgb_512)
        hr_256 = self.full_encoder(torch.cat([stem_512, rgb_512, cues_512], dim=1))
        mask_up = F.interpolate(mask, size=half_256.shape[-2:], mode='bilinear', align_corners=False)
        detail_up = F.interpolate(
            self.detail_proj(detail_128), size=half_256.shape[-2:], mode='bilinear', align_corners=False
        )
        h_feat = self.fuse_256(
            torch.cat([hr_256, self.half_proj(half_256), detail_up, self.mask_proj(mask_up)], dim=1)
        )
        ms = self.ms_pw(F.gelu(self.dw_d1(h_feat) + self.dw_d3(h_feat)))
        z = (h_feat + ms) * self.sem_gate(mask_up)
        return base_256 + self.inject(z)


@DET_MODELS.register_module()
class CloudSegPixelDecoder(MSDeformAttnPixelDecoder):
    """Semantic-gated multi-scale pixel decoder extended with HighResBoundaryPyramid (HRPB)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.boundary = DetailBoundary()
        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51002)
            self.merge = nn.Sequential(
                nn.Conv2d(256, 32, 1),
                nn.GELU(),
                nn.Conv2d(32, 128, 1),
            )
            nn.init.zeros_(self.merge[-1].weight)
            nn.init.zeros_(self.merge[-1].bias)
        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51102)
            self.gate = nn.Sequential(
                nn.Conv2d(128, 32, 1),
                nn.GELU(),
                nn.Conv2d(32, 128, 1),
                nn.Sigmoid(),
            )
        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51602)
            self.hr_pyramid = HighResBoundaryPyramid()
        self.last_mask = None

    def forward(self, feats):
        assert len(feats) == 10, f'Expected 10-tuple features from CloudSegBackbone, got {len(feats)}'
        mask, memory = super().forward(feats[:4])
        fine, mid = feats[6], feats[7]
        mid_up = F.interpolate(mid, size=fine.shape[-2:], mode='bilinear', align_corners=False)
        cal_feats = torch.cat((fine, mid_up), 1) * self.gate(mask)
        mask = mask + self.merge(torch.cat((mask, cal_feats), 1))
        out = self.boundary(mask, feats[4], feats[5])
        out = self.hr_pyramid(out, mask, feats[6], feats[4], feats[8], feats[9])
        self.last_mask = out
        return self.last_mask, memory
