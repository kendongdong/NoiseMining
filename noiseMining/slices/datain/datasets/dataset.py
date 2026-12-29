import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SIZE = (256, 256)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_names(path):
    with open(path) as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f'Empty image list: {path}')
    return names


class MyTestData(Dataset):
    def __init__(self, image_root, names=None):
        self.image_root = image_root
        self.files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(image_root))
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))}
        self.names = list(self.files) if names is None else names
        if not self.names:
            raise ValueError(f'No images selected in {image_root}')
        missing = [name for name in self.names if name not in self.files]
        if missing:
            raise FileNotFoundError(f'{len(missing)} missing images in {image_root}, first: {missing[0]}')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = Image.open(os.path.join(self.image_root, self.files[name])).convert('RGB')
        width, height = image.size
        image = np.array(image.resize(SIZE, Image.BILINEAR), dtype=np.float32)
        image = torch.from_numpy(image).permute(2, 0, 1) / 255
        return {'image': (image - MEAN) / STD, 'name': name, 'height': height, 'width': width}


class MyData(MyTestData):
    def __init__(self, image_root, noisy_root, names):
        if names is None:
            raise ValueError('Training requires an explicit image list')
        super().__init__(image_root, names)
        self.noisy_root = noisy_root
        for name in self.names:
            path = os.path.join(noisy_root, name + '.png')
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Missing noisy label: {path}')

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        label = Image.open(os.path.join(self.noisy_root, sample['name'] + '.png')).convert('L')
        label = np.array(label.resize(SIZE, Image.BILINEAR))
        sample['noisy_label'] = torch.from_numpy(label > 127).float().unsqueeze(0)
        return sample
