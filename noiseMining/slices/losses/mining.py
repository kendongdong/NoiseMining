import torch
import torch.nn as nn

from .binarycrossentropy import BinaryCrossEntropy
from .correctloss import CorrectLoss
from .selectloss import SelectLoss


class NoiseMiningLoss(nn.Module):
    """Plain cross entropy for the warm-up, OSM until epoch tc, then PNC."""

    def __init__(self, tc=5, warmup=1, momentum=0.7):
        super().__init__()
        self.tc = tc
        self.warmup = warmup
        self.momentum = momentum
        self.bce = BinaryCrossEntropy()
        self.select = SelectLoss()
        self.correct = CorrectLoss()
        self.history = {}  # image name -> averaged foreground probability

    def stage(self, epoch):
        if epoch <= self.warmup:
            return 'warmup'
        return 'osm' if epoch <= self.tc else 'pnc'

    @torch.no_grad()
    def update_history(self, names, logits):
        probs = logits.softmax(dim=1)[:, 1:2].cpu()
        for name, prob in zip(names, probs):
            if name in self.history:
                self.history[name].lerp_(prob, 1 - self.momentum)
            else:
                self.history[name] = prob.clone()

    def forward(self, logits, targets, names, epoch):
        stage = self.stage(epoch)
        inliers = None
        if stage == 'osm':
            loss, inliers = self.select(logits, targets)
        elif stage == 'pnc':
            history = torch.stack([self.history[n] for n in names]).to(targets)
            loss, inliers = self.correct(logits, targets, history)
        else:
            loss = self.bce(logits, targets)

        self.update_history(names, logits)
        return loss, inliers
