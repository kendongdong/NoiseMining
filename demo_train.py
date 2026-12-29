import argparse
import os

from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True, help='folder with MSRA-B_image and MSRA-B_noisy')
    parser.add_argument('--noisy-root', help='default: DATA_ROOT/MSRA-B_noisy')
    parser.add_argument('--train-list', default='noiseMining/parameters/train_MSRA-B.txt')
    parser.add_argument('--output', default='checkpoints')
    parser.add_argument('--tc', type=int, default=5, help='last epoch of OSM')
    parser.add_argument('--warmup', type=int, default=1, help='epochs before OSM')
    parser.add_argument('--epochs', type=int, default=31)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=1e-4)
    parser.add_argument('--power', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--device', help='e.g. cuda:0 or cpu')
    parser.add_argument('--multi-gpu', action='store_true')
    parser.add_argument('--amp', action='store_true', help='bf16 mixed precision, single GPU')
    parser.add_argument('--save-freq', type=int, default=5)
    parser.add_argument('--weights-only', action='store_true', help='do not save latest.pth')
    parser.add_argument('--resume', help='path to latest.pth')
    args = parser.parse_args()
    if args.amp and args.multi_gpu:
        parser.error('--amp only works on a single GPU')
    args.noisy_root = args.noisy_root or os.path.join(args.data_root, 'MSRA-B_noisy')
    return args


if __name__ == '__main__':
    Trainer(parse_args()).train()
