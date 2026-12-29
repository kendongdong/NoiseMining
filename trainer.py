import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from noiseMining.optim.adam_inverse import adam_inverse
from noiseMining.slices.datain.datasets.dataset import MyData, read_names
from noiseMining.slices.losses.mining import NoiseMiningLoss
from noiseMining.slices.networks.memorynet import memorynet
from utils import get_device, load_checkpoint, set_seeds


class Trainer:
    def __init__(self, args):
        set_seeds(args.seed)
        torch.backends.cudnn.benchmark = True
        self.args = args
        self.device = get_device(args.device)

        dataset = MyData(os.path.join(args.data_root, 'MSRA-B_image'), args.noisy_root,
                         read_names(args.train_list))
        self.loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                 num_workers=args.num_workers, pin_memory=True)

        self.model = memorynet(pretrained=not args.resume).to(self.device)
        if args.amp:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.network = nn.DataParallel(self.model) if args.multi_gpu else self.model
        self.criterion = NoiseMiningLoss(args.tc, args.warmup)
        self.optimizer, self.scheduler = adam_inverse(
            self.model.parameters(), args.lr, args.gamma, args.power)

        self.start_epoch = 1
        os.makedirs(args.output, exist_ok=True)
        if args.resume:
            self.load(args.resume)

    def save(self, epoch):
        state = {'epoch': epoch, 'model': self.model.state_dict()}
        torch.save(state, os.path.join(self.args.output, 'model.pth'))
        if self.args.weights_only:
            return
        # the history of all training images is needed to resume
        state.update(optimizer=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict(),
                     history=self.criterion.history,
                     rng=torch.get_rng_state())
        torch.save(state, os.path.join(self.args.output, 'latest.pth'))

    def load(self, path):
        state = load_checkpoint(path)
        if 'optimizer' not in state:
            raise ValueError('Use latest.pth for --resume. model.pth contains only model weights.')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.criterion.history = state['history']
        torch.set_rng_state(state['rng'])
        self.start_epoch = state['epoch'] + 1

    def train(self):
        for epoch in range(self.start_epoch, self.args.epochs + 1):
            loss, outliers = self.train_one_epoch(epoch)
            print(f'epoch {epoch}/{self.args.epochs} [{self.criterion.stage(epoch)}] '
                  f'loss {loss:.4f} outliers {outliers:.2%}', flush=True)
            if epoch % self.args.save_freq == 0 or epoch == self.args.epochs:
                self.save(epoch)

    def train_one_epoch(self, epoch):
        self.network.train()
        total_loss = outliers = 0
        for data in self.loader:
            images = data['image'].to(self.device, non_blocking=True)
            labels = data['noisy_label'].to(self.device, non_blocking=True)

            # flip the output back so that the history stays aligned with the image
            flip = torch.rand(()).item() < 0.5
            with torch.autocast(self.device.type, torch.bfloat16, enabled=self.args.amp):
                logits = self.network(images.flip(3) if flip else images)
            logits = logits.float()
            if flip:
                logits = logits.flip(3)

            loss, inliers = self.criterion(logits, labels, data['name'], epoch)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item() * len(images)
            if inliers is not None:
                outliers += (~inliers).float().mean().item() * len(images)
        n = len(self.loader.dataset)
        return total_loss / n, outliers / n
