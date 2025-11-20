
\"\"\"SegFormer MiT-B0 placeholder integration.

This module tries to import timm and use 'mit_b0' if available. If timm is not installed or model not found,
a lightweight ConvEncoder fallback is provided so the code runs without external model downloads.
\"\"\"
import torch
import torch.nn as nn

class ConvStem(nn.Module):
    def __init__(self, in_ch=3, embed_dim=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, embed_dim, 3, padding=1, stride=2),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, stride=2),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.stem(x)

class SmallMiTLike(nn.Module):
    def __init__(self, in_ch=3, embed_dim=32):
        super().__init__()
        # 4 stages with increasing channels
        self.s1 = nn.Sequential(nn.Conv2d(in_ch, embed_dim, 3, padding=1, stride=2), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True))
        self.s2 = nn.Sequential(nn.Conv2d(embed_dim, embed_dim*2, 3, padding=1, stride=2), nn.BatchNorm2d(embed_dim*2), nn.ReLU(inplace=True))
        self.s3 = nn.Sequential(nn.Conv2d(embed_dim*2, embed_dim*4, 3, padding=1, stride=2), nn.BatchNorm2d(embed_dim*4), nn.ReLU(inplace=True))
        self.s4 = nn.Sequential(nn.Conv2d(embed_dim*4, embed_dim*8, 3, padding=1, stride=2), nn.BatchNorm2d(embed_dim*8), nn.ReLU(inplace=True))

    def forward(self, x):
        f1 = self.s1(x)   # 1/2
        f2 = self.s2(f1)  # 1/4
        f3 = self.s3(f2)  # 1/8
        f4 = self.s4(f3)  # 1/16
        return [f1, f2, f3, f4]

def build_mit_b0_fallback(in_ch=3, embed_dim=32):
    return SmallMiTLike(in_ch=in_ch, embed_dim=embed_dim)

# Try to import timm's MiT if available (best-effort)
try:
    import timm
    from timm.models.registry import create_model
    def build_mit_b0(pretrained=False):
        try:
            m = create_model('mit_b0', pretrained=pretrained)
            return m
        except Exception as e:
            # fallback
            return build_mit_b0_fallback()
except Exception:
    # timm not available; define build_mit_b0 to return fallback
    def build_mit_b0(pretrained=False):
        return build_mit_b0_fallback()
