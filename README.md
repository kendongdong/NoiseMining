# Pixel-Level Noise Mining for Weakly Supervised Salient Object Detection

PyTorch implementation of our [IEEE TNNLS 2025 paper](https://doi.org/10.1109/TNNLS.2025.3575255).

![Overview of outlier selection (OSM) and pixel-level noise correction (PNC)](assets/overview.png)

## Setup

```bash
pip install -r requirements.txt
```

Use the splits in `noiseMining/parameters/` and match each training image with a grayscale PNG label.

```text
MSRA-B/
├── MSRA-B_image/       # RGB images for both splits, e.g. 0_0_147.jpg
└── MSRA-B_noisy/       # Noisy training maps, e.g. 0_0_147.png
```

## Train

```bash
python demo_train.py --data-root MSRA-B --amp
```

## Test

```bash
python demo_test.py --image-root MSRA-B/MSRA-B_image \
    --list noiseMining/parameters/test_MSRA-B.txt \
    --checkpoint checkpoints/model.pth
```

Saliency maps are saved in `results/` at the original image resolution.

## Citation

```bibtex
@article{liu2025pixel,
  title={Pixel-Level Noise Mining for Weakly Supervised Salient Object Detection},
  author={Liu, Kendong and Feng, Mingtao and Zhao, Wei and Sun, Jingtao and Dong, Weisheng and Wang, Yaonan and Mian, Ajmal},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  volume={36},
  number={10},
  pages={18815--18829},
  year={2025},
  doi={10.1109/TNNLS.2025.3575255}
}
```
