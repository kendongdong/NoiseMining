import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from noiseMining.slices.datain.datasets.dataset import MyTestData, read_names
from noiseMining.slices.networks.memorynet import memorynet
from utils import get_device, load_checkpoint


@torch.no_grad()
def main(args):
    device = get_device(args.device)
    names = read_names(args.list) if args.list is not None else None
    loader = DataLoader(MyTestData(args.image_root, names), batch_size=args.batch_size,
                        num_workers=args.num_workers)
    net = memorynet(pretrained=False)
    net.load_state_dict(load_checkpoint(args.checkpoint)['model'])
    net.to(device).eval()

    os.makedirs(args.output, exist_ok=True)
    for data in loader:
        probs = net(data['image'].to(device)).softmax(dim=1)[:, 1:2]
        for prob, name, h, w in zip(probs, data['name'], data['height'], data['width']):
            prob = F.interpolate(prob[None], size=(int(h), int(w)), mode='bilinear', align_corners=False)
            prob = (prob[0, 0] * 255).round().byte().cpu().numpy()
            Image.fromarray(prob).save(os.path.join(args.output, name + '.png'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--list', help='image names, default: all images in the folder')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', default='results')
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device')
    main(parser.parse_args())
