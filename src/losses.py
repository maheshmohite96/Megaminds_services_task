import torch
import torch.nn.functional as F

def dice_loss(inputs, targets, eps=1e-6):
    probs = F.softmax(inputs, dim=1)[:,1,...]
    targets_f = (targets>0).float()
    num = 2 * (probs * targets_f).sum()
    den = probs.sum() + targets_f.sum() + eps
    return 1 - num/den

def boundary_consistency_loss(seg_logits, edge_pred, targets):
    probs = F.softmax(seg_logits, dim=1)[:,1,...]
    gx = torch.abs(probs[:,:,1:,:] - probs[:,:,:-1,:])
    gy = torch.abs(probs[:,:,:,1:] - probs[:,:,:,:-1])
    g = torch.zeros_like(probs)
    if gx.numel() > 0:
        g[:,:,1:,:] += gx
    if gy.numel() > 0:
        g[:,:,:,1:] += gy
    e = edge_pred.squeeze(1)
    return F.mse_loss(g, e)
