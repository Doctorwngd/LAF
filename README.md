# LAF

**Learning Along Flat Directions: Flatness-Guided Regularization for Continual Learning**

Haotong Wen, Xiangkun Wang, Yi Xu, Haoyu Luo, Xiao Liu, Peng Zhou, Longkun Guo, and Kewen Liao.

[Appendix (PDF)](https://github.com/Doctorwngd/LAF/blob/main/appendix.pdf) · [Paper and appendix (PDF)](https://github.com/Doctorwngd/LAF/blob/main/docs/LAF-extended.pdf)

## Setup

Use Linux, Python 3.8 and an NVIDIA GPU with CUDA 11.8 support. Run the commands from the repository root.

```bash
python -m pip install torch==2.4.1 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
mkdir -p data
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
```

## Data

Place the archive for the dataset you want to run in `data/`. The first run builds the cache automatically. Later runs reuse it.

| Dataset | Archive |
| --- | --- |
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | `cifar-100-python.tar.gz` |
| [MiniImageNet](https://github.com/renmengye/few-shot-ssl-public#miniimagenet) ([archived split](dataloader/miniimagenet.py)) | `mini-imagenet.tar.gz` |
| [Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip) | `tiny-imagenet-200.zip` |

## Training

### CIFAR-100 / AlexNet (10 tasks)

```bash
python main.py cifar100 \
  --lr 0.05 --batch-size 64 --epochs 200 --seed 5 \
  --energy 0.970 --increment 0.003 --activation-samples 125 \
  --lambda 0.01 --alpha 1.25 --probes 500
```

### MiniImageNet / Reduced ResNet-18 (20 tasks)

```bash
python main.py miniimagenet \
  --lr 0.1 --batch-size 64 --epochs 100 --seed 37 \
  --energy 0.985 --increment 0.00075 --activation-samples 100 \
  --lambda 0.05 --alpha 1.0 --probes 400
```

### TinyImageNet / Reduced ResNet-18 (25 tasks)

```bash
python main.py tinyimagenet \
  --lr 0.1 --batch-size 64 --epochs 100 --seed 37 \
  --energy 0.980 --increment 0.00075 --activation-samples 100 \
  --lambda 0.1 --alpha 1.9 --probes 400
```
