import random

import numpy as np
import torch


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name=None):
    return torch.device(name or ('cuda' if torch.cuda.is_available() else 'cpu'))


def load_checkpoint(path):
    """Remove obsolete MemoryNet layers while keeping strict loading for active layers."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = state['model']
    obsolete = {'conv_w2', 'conv_w3', 'conv_w4', 'conv_w5', 'conv_fcn2_1', 'conv_h_1', 'conv_c_1'}
    removed = {f'{layer}.{key}' for layer in obsolete for key in ('weight', 'bias')} & model.keys()
    if not removed:
        return state

    if 'optimizer' in state:
        # Trainer saves one Adam group in model registration order, without BN buffers.
        group, = state['optimizer']['param_groups']
        names = [key for key in model if key.endswith(('.weight', '.bias'))]
        if len(names) != len(group['params']):
            raise ValueError('Checkpoint parameters do not match the saved optimizer')
        keep = []
        for name, index in zip(names, group['params']):
            if name in removed:
                state['optimizer']['state'].pop(index, None)
            else:
                keep.append(index)
        group['params'] = keep

    for key in removed:
        del model[key]
    return state
