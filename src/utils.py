import numpy as np
import matplotlib.pyplot as plt
import torch

def visualize_prediction(image_tensor, mask, pred, edge_pred=None, save_path=None):
    img = (image_tensor.permute(1,2,0).cpu().numpy() * 255).astype('uint8')
    ncols = 4 if edge_pred is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4*ncols,4))
    axes[0].imshow(img); axes[0].set_title('Image'); axes[0].axis('off')
    axes[1].imshow(mask.cpu().numpy()); axes[1].set_title('GT'); axes[1].axis('off')
    axes[2].imshow(pred.cpu().numpy()); axes[2].set_title('Pred'); axes[2].axis('off')
    if edge_pred is not None:
        axes[3].imshow(edge_pred.squeeze().cpu().numpy()); axes[3].set_title('Edge'); axes[3].axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
