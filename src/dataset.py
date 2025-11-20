import os
from glob import glob
from PIL import Image
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class SimpleSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None, multiclass=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.multiclass = multiclass
        self.img_paths = sorted(glob(os.path.join(img_dir, '*')))
        self.mask_paths = sorted(glob(os.path.join(mask_dir, '*')))
        if len(self.img_paths) != len(self.mask_paths):
            # try matching by filename (jpg -> png)
            img_names = [os.path.splitext(os.path.basename(p))[0] for p in self.img_paths]
            mask_map = {os.path.splitext(os.path.basename(p))[0]: p for p in self.mask_paths}
            matched_imgs = []
            matched_masks = []
            for i,p in enumerate(self.img_paths):
                name = img_names[i]
                if name in mask_map:
                    matched_imgs.append(p)
                    matched_masks.append(mask_map[name])
            self.img_paths = matched_imgs
            self.mask_paths = matched_masks

    def __len__(self):
        return len(self.img_paths)

    def _load_image(self, p):
        return np.array(Image.open(p).convert('RGB'))

    def _load_mask(self, p):
        m = np.array(Image.open(p).convert('L'))
        if self.multiclass:
            return m.astype(np.int64)
        return (m > 0).astype(np.uint8)

    def _edge_from_mask(self, mask):
        mask_f = mask.astype(np.float32)
        gx = cv2.Sobel(mask_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(mask_f, cv2.CV_32F, 0, 1, ksize=3)
        g = np.sqrt(gx*gx + gy*gy)
        edge = (g > 0).astype(np.uint8)
        return edge

    def __getitem__(self, idx):
        img = self._load_image(self.img_paths[idx])
        mask = self._load_mask(self.mask_paths[idx])
        edge = self._edge_from_mask(mask)

        img_t = transforms.ToTensor()(img)
        mask_t = torch.from_numpy(mask).long()
        edge_t = torch.from_numpy(edge).float()

        return img_t, mask_t, edge_t
