import math

import torch
import torch.nn as nn

from .binarycrossentropy import pixel_losses


class CorrectLoss(nn.Module):
    """Pixel-level noise correction module (PNC)."""

    @torch.no_grad()
    def correct(self, targets, history):
        inliers = (history > 0.5) == (targets > 0.5)
        # outliers are relabelled with the class predicted so far
        labels = torch.where(inliers, targets, (history > 0.5).to(targets))
        entropy = -torch.xlogy(history, history) - torch.xlogy(1 - history, 1 - history)
        epsilon = (1 - entropy / math.log(2)).clamp(0, 1)
        weights = epsilon.masked_fill(inliers, 1)
        return labels, weights, inliers

    def forward(self, logits, targets, history):
        labels, weights, inliers = self.correct(targets, history)
        ce, threshold = pixel_losses(logits, labels)
        keep = ce < threshold
        loss = (ce * weights * keep).flatten(1).sum(1) / keep.flatten(1).sum(1).clamp(min=1)
        return loss.mean(), inliers
