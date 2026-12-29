import torch.nn as nn

from .binarycrossentropy import pixel_losses


class SelectLoss(nn.Module):
    """Outlier selection module (OSM)."""

    def forward(self, logits, targets):
        ce, threshold = pixel_losses(logits, targets)
        inliers = ce < threshold
        # average over the inliers of each image
        loss = (ce * inliers).flatten(1).sum(1) / inliers.flatten(1).sum(1).clamp(min=1)
        return loss.mean(), inliers
