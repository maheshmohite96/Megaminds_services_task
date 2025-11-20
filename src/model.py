import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.net(x)

class UNetEdge(nn.Module):
    def __init__(self, num_classes=2, base_ch=32):
        super().__init__()
        self.inc = DoubleConv(3, base_ch)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch, base_ch*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*2, base_ch*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base_ch*4, base_ch*8))

        self.up3 = nn.ConvTranspose2d(base_ch*8, base_ch*4, 2, 2)
        self.conv3 = DoubleConv(base_ch*8, base_ch*4)
        self.up2 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, 2)
        self.conv2 = DoubleConv(base_ch*4, base_ch*2)
        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, 2)
        self.conv1 = DoubleConv(base_ch*2, base_ch)

        self.seg_head = nn.Conv2d(base_ch, num_classes, 1)
        self.edge_head = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x):
        c1 = self.inc(x)
        c2 = self.down1(c1)
        c3 = self.down2(c2)
        c4 = self.down3(c3)

        u3 = self.up3(c4)
        u3 = torch.cat([u3, c3], dim=1); u3 = self.conv3(u3)
        u2 = self.up2(u3)
        u2 = torch.cat([u2, c2], dim=1); u2 = self.conv2(u2)
        u1 = self.up1(u2)
        u1 = torch.cat([u1, c1], dim=1); u1 = self.conv1(u1)

        seg_logits = self.seg_head(u1)
        edge_logits = self.edge_head(u1)
        return seg_logits, edge_logits
