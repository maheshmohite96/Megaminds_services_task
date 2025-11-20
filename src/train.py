import os
import argparse
import torch
from torch.utils.data import DataLoader
from src.dataset import SimpleSegDataset
from src.model import UNetEdge
from src.losses import dice_loss, boundary_consistency_loss
import torch.nn.functional as F
from glob import glob

def train_one_epoch(model, loader, optim, device):
    model.train()
    running_loss = 0.0
    for img, mask, edge in loader:
        img = img.to(device)
        mask = mask.to(device)
        edge = edge.to(device).unsqueeze(1)
        seg_logits, edge_logits = model(img)

        ce = F.cross_entropy(seg_logits, mask)
        dloss = dice_loss(seg_logits, mask)
        edge_bce = F.binary_cross_entropy_with_logits(edge_logits, edge)
        bcons = boundary_consistency_loss(seg_logits, torch.sigmoid(edge_logits), mask)

        loss = ce + dloss + 0.5*edge_bce + 0.2*bcons
        optim.zero_grad(); loss.backward(); optim.step()
        running_loss += loss.item()
    return running_loss / max(len(loader),1)

def evaluate(model, loader, device):
    model.eval(); total_iou = 0.0; n=0
    with torch.no_grad():
        for img, mask, edge in loader:
            img = img.to(device); mask = mask.to(device)
            seg_logits, edge_logits = model(img)
            preds = torch.argmax(seg_logits, dim=1)
            inter = ((preds==1) & (mask==1)).sum().item()
            union = ((preds==1) | (mask==1)).sum().item()
            iou = inter / (union + 1e-6) if union>0 else 0.0
            total_iou += iou; n+=1
    return total_iou / max(n,1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data/sample_images')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=3)
    args = parser.parse_args()

    img_dir = os.path.join(args.data_root, 'images')
    mask_dir = os.path.join(args.data_root, 'masks')
    os.makedirs(img_dir, exist_ok=True); os.makedirs(mask_dir, exist_ok=True)

    imgs = sorted(glob(os.path.join(img_dir, '*')))
    masks = sorted(glob(os.path.join(mask_dir, '*')))
    if len(imgs)==0 or len(masks)==0:
        print('No images or masks found in data/sample_images/images and masks. Please add a small sample dataset to proceed.')
        return

    split = int(0.8 * len(imgs))
    train_imgs, val_imgs = imgs[:split], imgs[split:]
    train_masks, val_masks = masks[:split], masks[split:]
    train_ds = SimpleSegDataset(img_dir, mask_dir)
    val_ds = SimpleSegDataset(img_dir, mask_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNetEdge(num_classes=2).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, args.epochs+1):
        tr_loss = train_one_epoch(model, train_loader, optim, device)
        val_iou = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} train_loss={tr_loss:.4f} val_iou={val_iou:.4f}")
        os.makedirs('experiments/logs', exist_ok=True)
        torch.save(model.state_dict(), f"experiments/logs/checkpoint_epoch{epoch}.pth")

if __name__ == '__main__':
    main()
