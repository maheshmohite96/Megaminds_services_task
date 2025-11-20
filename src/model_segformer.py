
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.backbones.segformer import build_mit_b0

class EdgeFusionBlock(nn.Module):
    \"\"\"Simple fusion that modulates features with edge map\"\"\"
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(ch)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, feat, edge):
        # edge: (B,1,H,W) -> expand
        e = F.interpolate(edge, size=feat.shape[2:], mode='bilinear', align_corners=False)
        feat = feat * (1 + e)
        return self.relu(self.bn(self.conv(feat)))

class EdgeSegFormer(nn.Module):
    def __init__(self, num_classes=2, mit_pretrained=False):
        super().__init__()
        # build encoder (MiT-B0 or fallback)
        self.encoder = build_mit_b0(pretrained=mit_pretrained)
        # encoder may output list of features or be a single module. We handle both fallbacks.
        # Define simple decoder
        self.decode_conv = nn.ModuleList([nn.Conv2d(32*(2**i), 64, 1) for i in range(4)])
        self.fusion_blocks = nn.ModuleList([EdgeFusionBlock(64) for _ in range(4)])
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.seg_head = nn.Conv2d(64, num_classes, 1)
        self.edge_head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        # obtain features
        feats = None
        try:
            feats = self.encoder.forward_features(x)  # timm MiT
        except Exception:
            try:
                feats = self.encoder(x)  # fallback returns list
            except Exception:
                # last resort: treat encoder as identity
                feats = [x, x, x, x]
        # Normalize number of feats to 4
        if isinstance(feats, torch.Tensor):
            feats = [feats, feats, feats, feats]
        if len(feats) < 4:
            # pad
            while len(feats) < 4:
                feats.append(feats[-1])
        # decode: upsample to highest resolution among feats (feats[0])
        target_size = feats[0].shape[2:]
        processed = []
        for i, f in enumerate(feats[:4]):
            f_up = F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
            c = self.decode_conv[i](f_up)
            processed.append(c)
        # simple sum fusion
        fused = torch.stack(processed, dim=0).sum(dim=0)
        # apply edge fusion blocks iteratively (dummy edge guidance placeholder)
        # here we do not have external edge input, so we estimate a coarse edge from fused features
        edge_est = torch.sigmoid(torch.mean(fused, dim=1, keepdim=True))
        for blk in self.fusion_blocks:
            fused = blk(fused, edge_est)
        out = self.final_conv(fused)
        seg_logits = self.seg_head(out)
        edge_logits = self.edge_head(out)
        return seg_logits, edge_logits
