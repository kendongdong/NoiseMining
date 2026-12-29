import torch
import torch.nn as nn
import torch.nn.functional as F


def pixel_losses(logits, targets):
    """Per-pixel cross entropy and the selection threshold, both B x 1 x H x W."""
    log_probs = F.log_softmax(logits, dim=1)
    labels = torch.cat((1 - targets, targets), dim=1)
    ce = -(labels * log_probs).sum(dim=1, keepdim=True)
    threshold = -log_probs.mean(dim=1, keepdim=True)
    return ce, threshold


class BinaryCrossEntropy(nn.Module):
    def forward(self, logits, targets):
        ce, _ = pixel_losses(logits, targets)
        return ce.mean()
