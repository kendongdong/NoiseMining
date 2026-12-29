from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR


def adam_inverse(parameters, lr, gamma=1e-4, power=0.75):
    """Adam with the 'inv' policy of Caffe, updated every iteration."""
    optimizer = Adam(parameters, lr=lr, betas=(0.9, 0.999))
    scheduler = LambdaLR(optimizer, lambda step: (1 + gamma * step) ** (-power))
    return optimizer, scheduler
