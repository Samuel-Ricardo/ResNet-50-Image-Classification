"""Validation script - verifies Lab 7 implementation structure and imports."""
import sys

print("=" * 60)
print("LAB 7 - ResNet-50 Image Classification - Validation")
print("=" * 60)


try:
    import mindspore
    print(f"[OK] MindSpore version: {mindspore.__version__}")
except ImportError:
    print("[FAIL] MindSpore not available")
    sys.exit(1)


try:
    from easydict import EasyDict as edict
    print("[OK] easydict available")
except ImportError:
    print("[FAIL] easydict not available")
    sys.exit(1)


try:
    from model import resnet50, ResidualBlock, ResNet
    net = resnet50(class_num=5)
    print("[OK] ResNet-50 model instantiated (5 classes)")
except Exception as e:
    print(f"[FAIL] Model instantiation: {e}")
    sys.exit(1)


try:
    import numpy as np
    from mindspore import Tensor


    dummy_input = Tensor(
        np.random.randn(1, 3, 224, 224).astype(np.float32)
    )
    output = net(dummy_input)
    assert output.shape == (1, 5), f"Expected (1,5), got {output.shape}"
    print(f"[OK] Forward pass: input (1,3,224,224) -> output {output.shape}")
except Exception as e:
    print(f"[FAIL] Forward pass: {e}")
    sys.exit(1)


import os

data_paths = [
    'flowers/flower_photos_train',
    'flowers/flower_photos_test',
]

for path in data_paths:
    if os.path.isdir(path):
        classes = [d for d in os.listdir(path)
                   if os.path.isdir(os.path.join(path, d))]
        print(f"[OK] Dataset found: {path} ({len(classes)} classes)")
    else:
        print(f"[WARN] Dataset not found: {path} (download required)")


ckpt_path = (
    "model_resnet/resnet50_ascend_v170_imagenet2012_"
    "official_cv_top1acc76.97_top5acc93.44.ckpt"
)

if os.path.isfile(ckpt_path):
    print(f"[OK] Pretrained checkpoint found")
else:
    print(f"[WARN] Pretrained checkpoint not found (download required)")

print()
print("=" * 60)
print("STRUCTURAL VALIDATION COMPLETE")
print("=" * 60)
