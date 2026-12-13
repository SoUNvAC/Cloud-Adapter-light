"""CloudSeg backbone with frozen DINOv3-L/16, LoRA-r16, and closed-loop sub-patch adaptation."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from mmseg.registry import MODELS

from dinov3_loader import build_dinov3_encoder


class SpatialPrior(nn.Module):
    """Lightweight multi-scale spatial pyramid extracting 1/1 to 1/16 RGB detail."""

    def __init__(self, width=64):
        super().__init__()

        def conv(cin, cout, stride=1, groups=1):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride, 1, groups=groups, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            conv(width, width, groups=width),
        )
        self.down = nn.ModuleList([
            nn.Sequential(
                conv(width, width, 2, width),
                nn.Conv2d(width, width, 1, bias=False),
                nn.BatchNorm2d(width),
            )
            for _ in range(4)
        ])

    def forward(self, image):
        values = [self.stem(image)]
        for block in self.down:
            values.append(block(values[-1]))
        size = values[-1].shape[-2:]
        context = sum(F.adaptive_avg_pool2d(v, size) for v in values)
        self.half_detail = values[1]
        return context, values[2]


class ContextInteraction(nn.Module):
    """Low-rank cross-attention injecting multi-scale spatial context into ViT patch tokens."""

    def __init__(self, dim=1024, width=64, rank=8, heads=8, head_dim=64):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim

        def linear(cin, cout):
            return nn.Sequential(
                nn.Linear(cin, rank, bias=False),
                nn.Linear(rank, cout, bias=False),
            )

        self.q = linear(dim, inner)
        self.k = linear(width, inner)
        self.v = linear(width, inner)
        self.out = linear(inner, dim)

    def forward(self, patches, context):
        context = context.flatten(2).transpose(1, 2)

        def split(t):
            return t.reshape(t.shape[0], t.shape[1], self.heads, self.head_dim).transpose(1, 2)

        q = split(self.q(patches))
        k = split(self.k(context))
        v = split(self.v(context))
        update = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return patches + self.out(update)


class OutputFeatureResidual(nn.Module):
    """Four stage-specific zero-initialized rank-8 output residual branches."""

    def __init__(self, dim=1024):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, 8, 1), nn.GELU(), nn.Conv2d(8, dim, 1))
            for _ in range(4)
        ])
        for branch in self.branches:
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def forward(self, feature, slot):
        return feature + self.branches[slot](feature)


class ShadowRedistribution(nn.Module):
    """Sub-patch 1/4 detail and photometric texture modulation at the finest feature level."""

    def __init__(self, dim=1024, conserve=True, contrast=False, normalized=False, ordinal=False):
        super().__init__()
        self.dim = dim
        self.register_buffer('conserve_mode', torch.tensor(conserve, dtype=torch.bool))
        self.register_buffer('contrast_mode', torch.tensor(contrast, dtype=torch.bool))
        self.contrast_enabled = True
        self.detail = nn.Conv2d(64, 16, 1)
        self.semantic = nn.Conv2d(dim, 16, 1)
        self.mix = nn.Sequential(
            nn.Conv2d(32, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32),
            nn.GELU(),
            nn.Conv2d(32, 16, 1),
            nn.GELU(),
        )
        self.shadow = nn.Conv2d(16, 1, 1)
        self.inject = nn.Conv2d(16, dim, 1, bias=False)
        nn.init.zeros_(self.inject.weight)

        self.register_buffer('normalized_mode', torch.tensor(normalized, dtype=torch.bool))
        self.evidence = nn.Sequential(
            nn.Conv2d(12, 16, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.GELU(),
        )
        self.evidence_inject = nn.Conv2d(16, dim, 1, bias=False)
        nn.init.zeros_(self.evidence_inject.weight)
        self.evidence_enabled = True
        self.rgb = None
        self.last_direction = None

        self.register_buffer('ordinal_mode', torch.tensor(ordinal, dtype=torch.bool))
        self.ordinal = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.GELU(),
        )
        self.ordinal_inject = nn.Conv2d(16, dim, 1, bias=False)
        nn.init.zeros_(self.ordinal_inject.weight)
        self.ordinal_enabled = True
        self.enabled = True
        self.cnn = None
        self.native = None
        self.shadow_logits = None
        self.relative_change = None
        self.mean_residual = None

    def forward(self, native, detail):
        base = F.interpolate(native, size=detail.shape[-2:], mode='bilinear', align_corners=False)
        if not self.enabled:
            return torch.zeros_like(base)
        assert detail.shape[-2:] == (native.shape[-2] * 4, native.shape[-1] * 4)
        sem = self.semantic(
            F.layer_norm(native.permute(0, 2, 3, 1), (self.dim,)).permute(0, 3, 1, 2)
        )
        sem = F.interpolate(sem, size=detail.shape[-2:], mode='bilinear', align_corners=False)
        z = self.mix(torch.cat([self.detail(detail), sem], 1))
        self.shadow_logits = self.shadow(z)
        p = self.shadow_logits.sigmoid()
        if bool(self.contrast_mode) and self.contrast_enabled:
            p = p - F.interpolate(F.avg_pool2d(p, 4, 4), scale_factor=4, mode='nearest')
        detail_code = z * p
        if bool(self.conserve_mode):
            detail_code = detail_code - F.interpolate(
                F.avg_pool2d(detail_code, 4, 4), scale_factor=4, mode='nearest'
            )
        delta = self.inject(detail_code)
        if self.evidence_enabled:
            cue = self.texture_evidence(self.rgb, native)
            field = F.interpolate(
                self.evidence(cue), size=detail.shape[-2:], mode='bilinear', align_corners=False
            )
            delta = delta + self.evidence_inject(field)
            if self.ordinal_enabled:
                delta = delta + self.ordinal_inject(self.ordinal(self.ordinal_evidence(self.rgb)))
        self.relative_change = (delta.square().mean() / (base.square().mean() + 1e-12)).sqrt().detach()
        self.mean_residual = F.avg_pool2d(delta.detach(), 4, 4).abs().max()
        return delta

    def texture_evidence(self, rgb, native):
        with torch.no_grad():
            y = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
            y = F.avg_pool2d(y, 4, 4)
            p = F.pad(y, (1, 1, 1, 1), mode='replicate')
            gx = (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]) * 0.5
            gy = (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]) * 0.5

            def avg(t, k):
                return F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode='replicate'), k, 1)

            if bool(self.normalized_mode):
                denominator = avg(y, 3) + 0.02
                gx = gx / denominator
                gy = gy / denominator
            cues = []
            for k in (3, 7):
                xx = avg(gx.square(), k)
                yy = avg(gy.square(), k)
                xy = avg(gx * gy, k)
                energy = xx + yy
                u = (xx - yy) / (energy + 1e-5)
                v = 2 * xy / (energy + 1e-5)
                outer = 2 * k + 1

                def ring(t, inner_k=k, outer_k=outer):
                    return (avg(t, outer_k) * outer_k**2 - avg(t, inner_k) * inner_k**2) / (
                        outer_k**2 - inner_k**2
                    )

                e = torch.log1p(100 * energy)
                brightness = (y - ring(y)) / (ring(y) + 0.02)
                cues.extend([u, v, e, u - ring(u), v - ring(v), brightness])
            return torch.cat(cues, 1)

    def ordinal_evidence(self, rgb):
        with torch.no_grad():
            y = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
            h_y, w_y = y.shape[-2:]
            cues = []
            for radius in (1, 2, 4):
                p = F.pad(y, (radius,) * 4, mode='replicate')
                for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                    neighbor = p[
                        :,
                        :,
                        radius + dy * radius : radius + dy * radius + h_y,
                        radius + dx * radius : radius + dx * radius + w_y,
                    ]
                    diff = neighbor - y
                    cue = diff.sign() if bool(self.ordinal_mode) else torch.tanh(20 * diff)
                    cues.append(F.avg_pool2d(cue, 4, 4))
            local = torch.cat(cues, 1)

            def avg(t, k):
                return F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode='replicate'), k, 1)

            ring = (49 * avg(local, 7) - 9 * avg(local, 3)) / 40
            return torch.cat([local, local - ring], 1)


class LowRank(nn.Module):
    """Zero-initialized low-rank adapter (alpha / r = 1) foldable into linear weights."""

    def __init__(self, d=1024, r=16):
        super().__init__()
        self.a = nn.Linear(d, r, bias=False)
        self.b = nn.Linear(r, d, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(x))


class SpatialFeedbackBlock(nn.Module):
    """Multi-scale (3x3 + 7x7 DWConv) spatial feedback block gated by 1/16 pooled detail."""

    def __init__(self, width=64):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.dw3 = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.dw7 = nn.Conv2d(width, width, 7, padding=3, groups=width, bias=False)
        self.detail_gate = nn.Sequential(nn.Conv2d(width, width, 1), nn.Sigmoid())
        self.proj = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, base_delta, detail_32):
        z = self.norm(base_delta)
        multi = F.gelu(self.dw3(z) + self.dw7(z))
        gated = multi * self.detail_gate(detail_32)
        return base_delta + self.proj(gated)


class SubPatchRead(nn.Module):
    """4x4 intra-patch cross-attention reading 128^2 spatial cues back into 32^2 ViT tokens."""

    def __init__(self, dim=1024, width=64, rank=16):
        super().__init__()
        self.dim = dim
        self.width = width
        self.rank = rank
        self.norm_q = nn.LayerNorm(dim)
        self.norm_d = nn.GroupNorm(8, width)
        self.q = nn.Linear(dim, rank, bias=False)
        self.kv = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GELU(),
            nn.Conv2d(width, rank * 2, 1, bias=False),
        )
        self.sub_pe = nn.Parameter(torch.empty(1, 1, 16, rank))
        nn.init.normal_(self.sub_pe, std=0.02)
        self.out = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, tokens, detail):
        b_sz, n_tok, _ = tokens.shape
        h_d, w_d = detail.shape[-2:]
        assert h_d % 4 == 0 and w_d % 4 == 0 and (h_d // 4) * (w_d // 4) == n_tok
        kv_feat = self.kv(self.norm_d(detail))
        kv = F.unfold(kv_feat, kernel_size=4, stride=4).reshape(b_sz, 2, self.rank, 16, n_tok)
        kv = kv.permute(0, 1, 4, 3, 2)
        k_sub = kv[:, 0] + self.sub_pe
        v_sub = kv[:, 1]
        q_tok = self.q(self.norm_q(tokens)).unsqueeze(2)
        attn = ((q_tok * k_sub).sum(-1) * (self.rank ** -0.5)).softmax(dim=-1)
        read = (attn.unsqueeze(-1) * v_sub).sum(dim=-2)
        return self.out(read)


class SubPatchWrite(nn.Module):
    """128x128 sub-patch spatial modulator refining the 32^2 -> 128^2 feedback write path."""

    def __init__(self, width=64):
        super().__init__()
        self.norm_delta = nn.GroupNorm(8, width)
        self.norm_detail = nn.GroupNorm(8, width)
        self.fuse = nn.Sequential(
            nn.Conv2d(width * 2 + 3, width, 1, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.proj = nn.Conv2d(width, width, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, delta_128, detail_128, rgb_128):
        z = torch.cat([self.norm_delta(delta_128), self.norm_detail(detail_128), rgb_128], dim=1)
        return delta_128 + self.proj(self.fuse(z))


class MidPyramidRefine(nn.Module):
    """Sub-patch 1/8 (64x64) pyramid refinement using calibrated fine & mid spatial features."""

    def __init__(self, dim=1024, width=64):
        super().__init__()
        self.sem_down = nn.Sequential(
            nn.Conv2d(dim, 32, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + width * 2, 32, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.inject = nn.Conv2d(32, dim, 1)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def forward(self, pyr1_64, feat1_32, detail_128, mid_64):
        sem_64 = F.interpolate(
            self.sem_down(feat1_32), size=mid_64.shape[-2:], mode='bilinear', align_corners=False
        )
        det_64 = F.avg_pool2d(detail_128, 2, 2)
        return pyr1_64 + self.inject(self.fuse(torch.cat([sem_64, det_64, mid_64], dim=1)))


@MODELS.register_module()
class CloudSegBackbone(nn.Module):
    """Frozen DINOv3-L/16 backbone with LoRA-r16 and closed-loop sub-patch read-write adaptation."""

    def __init__(
        self,
        repo=None,
        weights=None,
        init_seed=50601,
        encoder=None,
        checkpoint_blocks=False,
        lora_rank=16,
    ):
        super().__init__()
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.lora_rank = int(lora_rank)
        self.peft_enabled = True
        self.lora_merged = False

        if encoder is None:
            if not repo or not Path(repo).exists():
                raise FileNotFoundError(
                    f'DINOV3 repository directory not found: {repo!r}. '
                    'Set DINOV3_REPO or pass --dinov3-repo to the official dinov3 clone.'
                )
            if not weights or not Path(weights).is_file():
                raise FileNotFoundError(
                    f'DINOv3-L/16 pretrained weights not found: {weights!r}. '
                    'Set DINOV3_WEIGHTS or pass --dinov3-weights.'
                )
            encoder = build_dinov3_encoder(repo)
            encoder.load_state_dict(torch.load(weights, map_location='cpu'), strict=True)

        self.encoder = encoder
        assert encoder.embed_dim == 1024 and encoder.patch_size == 16 and len(encoder.blocks) == 24
        assert encoder.n_storage_tokens == 4
        self.indices = (5, 11, 17, 23)

        # Isolate adapter initializations (both CPU & CUDA RNG) so head/data streams stay invariant.
        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(init_seed)
            self.spatial = SpatialPrior(width=64)
            self.interactions = nn.ModuleList([
                ContextInteraction(dim=1024, width=64) for _ in self.indices
            ])

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(init_seed + 2)
            self.output_residual = OutputFeatureResidual(dim=1024)

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(init_seed + 3)
            self.texture_adapter = ShadowRedistribution(dim=1024, ordinal=False)

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(50611)
            self.lora = nn.ModuleList([
                nn.ModuleDict({
                    name: LowRank(d=1024, r=self.lora_rank) for name in ('q', 'v', 'proj')
                })
                for _ in self.encoder.blocks
            ])
        for i, block in enumerate(self.encoder.blocks):
            def qkv_hook(module, args, out, slot=i):
                if not self.peft_enabled:
                    return out
                bank = self.lora[slot]
                dq = bank['q'](args[0])
                dv = bank['v'](args[0])
                return out + torch.cat((dq, torch.zeros_like(dq), dv), dim=-1)

            def proj_hook(module, args, out, slot=i):
                return out + self.lora[slot]['proj'](args[0]) if self.peft_enabled else out

            block.attn.qkv.register_forward_hook(qkv_hook)
            block.attn.proj.register_forward_hook(proj_hook)

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51001)
            self.feedback = nn.ModuleList(nn.Conv2d(1024, 64, 1) for _ in range(3))
            for layer in self.feedback:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51101)
            self.tex_sem_fuse = nn.Sequential(
                nn.Conv2d(1024, 64, 1),
                nn.GELU(),
                nn.Conv2d(64, 1024, 1),
            )
            nn.init.zeros_(self.tex_sem_fuse[-1].weight)
            nn.init.zeros_(self.tex_sem_fuse[-1].bias)
            self.half_feedback = nn.Sequential(
                nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
                nn.GELU(),
                nn.Conv2d(64, 64, 1),
            )
            nn.init.zeros_(self.half_feedback[-1].weight)
            nn.init.zeros_(self.half_feedback[-1].bias)
            self.spatial_feedback = nn.ModuleList(SpatialFeedbackBlock(64) for _ in range(3))

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51604)
            self.subpatch_reads = nn.ModuleList(
                SubPatchRead(dim=1024, width=64, rank=16) for _ in range(4)
            )

        with torch.random.fork_rng():
            torch.random.default_generator.manual_seed(51701)
            self.subpatch_writes = nn.ModuleList(SubPatchWrite(width=64) for _ in range(3))
            self.mid_pyr_refine = MidPyramidRefine(dim=1024, width=64)

        self.last_context = None
        self.last_detail = None
        self.encoder.requires_grad_(False)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        return self

    @torch.no_grad()
    def merge_lora_into_encoder(self):
        """Fold Q/V/proj LoRA branches into frozen DINOv3-L weights for zero-overhead deployment."""
        if self.lora_merged:
            return
        for i, block in enumerate(self.encoder.blocks):
            bank = self.lora[i]
            dq = bank['q'].b.weight @ bank['q'].a.weight
            dk = torch.zeros_like(dq)
            dv = bank['v'].b.weight @ bank['v'].a.weight
            block.attn.qkv.weight.add_(torch.cat((dq, dk, dv), dim=0))
            block.attn.proj.weight.add_(bank['proj'].b.weight @ bank['proj'].a.weight)
            block.attn.qkv._forward_hooks.clear()
            block.attn.proj._forward_hooks.clear()
        self.peft_enabled = False
        self.lora_merged = True

    def forward(self, image, adapt=True):
        if image.shape[-2] % 32 or image.shape[-1] % 32:
            raise ValueError('Input dimensions must be multiples of 32 for the four-level pyramid.')

        values = [self.spatial.stem(image)]
        for down in self.spatial.down:
            values.append(down(values[-1]))
        base_detail = values[2]  # 1/4 resolution (128x128 for 512x512 input)
        detail = base_detail
        context = sum(F.adaptive_avg_pool2d(v, values[-1].shape[-2:]) for v in values)  # 1/16 (32x32)

        x, (h_tok, w_tok) = self.encoder.prepare_tokens_with_masks(image)
        rope = self.encoder.rope_embed(H=h_tok, W=w_tok)
        rgb = (
            (
                image * image.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
                + image.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
            )
            / 255.0
        ).clamp(0, 1)
        self.texture_adapter.rgb = rgb
        rgb_128 = F.avg_pool2d(rgb, 4, 4)

        outputs = []
        features = []
        for i, block in enumerate(self.encoder.blocks):
            x = (
                checkpoint(block, x, rope, use_reentrant=False)
                if self.checkpoint_blocks and torch.is_grad_enabled() and x.requires_grad
                else block(x, rope)
            )
            if i not in self.indices:
                continue
            slot = self.indices.index(i)
            tokens = self.interactions[slot](x[:, 5:], context)
            tokens = tokens + self.subpatch_reads[slot](tokens, detail)
            x = torch.cat((x[:, :5], tokens), dim=1)

            semantic = self.encoder.norm(tokens).transpose(1, 2).reshape(-1, 1024, h_tok, w_tok)
            feature = self.output_residual(semantic, slot)
            features.append(feature)
            pyramid = F.interpolate(
                feature, scale_factor=(4, 2, 1, 0.5)[slot], mode='bilinear', align_corners=False
            )
            outputs.append(pyramid)

            if slot < 3:
                base_delta = self.feedback[slot](semantic)
                detail_32 = F.adaptive_avg_pool2d(detail, (h_tok, w_tok))
                base_delta = self.spatial_feedback[slot](base_delta, detail_32)
                delta = F.interpolate(
                    base_delta, size=detail.shape[-2:], mode='bilinear', align_corners=False
                )
                delta = self.subpatch_writes[slot](delta, detail, rgb_128)
                detail = detail + delta
                context = context + F.adaptive_avg_pool2d(delta, (h_tok, w_tok))

        guided_feat0 = features[0] + self.tex_sem_fuse(features[3] - features[0])
        outputs[0] = outputs[0] + self.texture_adapter(guided_feat0, detail)

        total_delta = detail - base_detail
        half_detail = values[1] + self.half_feedback(
            F.interpolate(total_delta, size=values[1].shape[-2:], mode='bilinear', align_corners=False)
        )
        self.last_context = context
        self.last_detail = detail

        mid_detail = values[3] + F.adaptive_avg_pool2d(total_delta, values[3].shape[-2:])
        outputs[1] = self.mid_pyr_refine(outputs[1], features[1], detail, mid_detail)
        return tuple(outputs) + (half_detail, F.avg_pool2d(rgb, 2), detail, mid_detail, values[0], rgb)
