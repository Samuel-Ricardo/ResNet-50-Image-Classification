#%%


import os
import numpy as np
import matplotlib.pyplot as plt
from easydict import EasyDict as edict

import mindspore
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore.dataset.vision import c_transforms as vision
from mindspore import context, Tensor
from mindspore.train import Model
from mindspore.nn.optim.momentum import Momentum
from mindspore.train.callback import (
    ModelCheckpoint,
    CheckpointConfig,
    LossMonitor
)
from mindspore.train.loss_scale_manager import FixedLossScaleManager
from mindspore.train.serialization import load_checkpoint, load_param_into_net

from model import resnet50


context.set_context(
    mode=context.GRAPH_MODE,
    device_target="CPU"
)
#%%


#%%

cfg = edict({
    'data_path': 'flowers/flower_photos_train',
    'test_path': 'flowers/flower_photos_test',
    'data_size': 3616,
    'HEIGHT': 224,
    'WIDTH': 224,
    '_R_MEAN': 123.68,
    '_G_MEAN': 116.78,
    '_B_MEAN': 103.94,
    '_R_STD': 1,
    '_G_STD': 1,
    '_B_STD': 1,
    '_RESIZE_SIDE_MIN': 256,
    '_RESIZE_SIDE_MAX': 512,
    'batch_size': 32,
    'num_class': 5,
    'epoch_size': 5,
    'loss_scale_num': 1024,
    'prefix': 'resnet-ai',
    'directory': './model_resnet',
    'save_checkpoint_steps': 10,
})
#%%


#%%

def read_data(path, config, usage="train"):
    dataset = ds.ImageFolderDataset(
        path,
        class_indexing={
            'daisy': 0, 'dandelion': 1,
            'roses': 2, 'sunflowers': 3, 'tulips': 4
        }
    )

    decode_op = vision.Decode()
    normalize_op = vision.Normalize(
        mean=[cfg._R_MEAN, cfg._G_MEAN, cfg._B_MEAN],
        std=[cfg._R_STD, cfg._G_STD, cfg._B_STD]
    )
    resize_op = vision.Resize(cfg._RESIZE_SIDE_MIN)
    center_crop_op = vision.CenterCrop((cfg.HEIGHT, cfg.WIDTH))
    horizontal_flip_op = vision.RandomHorizontalFlip()
    channelswap_op = vision.HWC2CHW()
    random_crop_decode_resize_op = vision.RandomCropDecodeResize(
        (cfg.HEIGHT, cfg.WIDTH),
        (0.5, 1.0), (1.0, 1.0),
        max_attempts=100
    )

    if usage == 'train':
        dataset = dataset.map(
            input_columns="image",
            operations=random_crop_decode_resize_op
        )
        dataset = dataset.map(
            input_columns="image",
            operations=horizontal_flip_op
        )
    else:
        dataset = dataset.map(
            input_columns="image", operations=decode_op
        )
        dataset = dataset.map(
            input_columns="image", operations=resize_op
        )
        dataset = dataset.map(
            input_columns="image", operations=center_crop_op
        )

    dataset = dataset.map(
        input_columns="image", operations=normalize_op
    )
    dataset = dataset.map(
        input_columns="image", operations=channelswap_op
    )

    if usage == 'train':
        dataset = dataset.shuffle(buffer_size=10000)
        dataset = dataset.batch(cfg.batch_size, drop_remainder=True)
    else:
        dataset = dataset.batch(1, drop_remainder=True)

    dataset = dataset.repeat(1)
    dataset.map_model = 4
    return dataset
#%%


#%%

de_train = read_data(cfg.data_path, cfg, usage="train")
de_test = read_data(cfg.test_path, cfg, usage="test")

print(
    'Number of training datasets: ',
    de_train.get_dataset_size() * cfg.batch_size
)
print(
    'Number of test datasets: ',
    de_test.get_dataset_size()
)
#%%


#%%


net = resnet50(class_num=cfg.num_class)


PRETRAINED_CKPT = (
    "model_resnet/resnet50_ascend_v170_imagenet2012_"
    "official_cv_top1acc76.97_top5acc93.44.ckpt"
)

param_dict = load_checkpoint(PRETRAINED_CKPT)


param_dict["end_point.weight"] = mindspore.Parameter(
    Tensor(param_dict["end_point.weight"][:5, :], mindspore.float32),
    name="variable"
)
param_dict["end_point.bias"] = mindspore.Parameter(
    Tensor(param_dict["end_point.bias"][:5, ], mindspore.float32),
    name="variable"
)


load_param_into_net(net, param_dict)
#%%


#%%


loss = nn.SoftmaxCrossEntropyWithLogits(
    sparse=True,
    reduction="mean"
)


train_step_size = de_train.get_dataset_size()

lr = nn.cosine_decay_lr(
    min_lr=0.0001,
    max_lr=0.001,
    total_step=train_step_size * cfg.epoch_size,
    step_per_epoch=train_step_size,
    decay_epoch=cfg.epoch_size
)


opt = Momentum(
    net.trainable_params(),
    lr,
    momentum=0.9,
    weight_decay=1e-4,
    loss_scale=cfg.loss_scale_num
)


loss_scale = FixedLossScaleManager(cfg.loss_scale_num, False)


model = Model(
    net,
    loss_fn=loss,
    optimizer=opt,
    loss_scale_manager=loss_scale,
    metrics={'acc'}
)
#%%


#%%

loss_cb = LossMonitor(per_print_times=train_step_size)


ckpt_config = CheckpointConfig(
    save_checkpoint_steps=cfg.save_checkpoint_steps,
    keep_checkpoint_max=1
)


ckpoint_cb = ModelCheckpoint(
    prefix=cfg.prefix,
    directory=cfg.directory,
    config=ckpt_config
)

print("============== Starting Training ==============")


model.train(
    cfg.epoch_size,
    de_train,
    callbacks=[loss_cb, ckpoint_cb],
    dataset_sink_mode=True
)

#%%


#%%


metric = model.eval(de_test)
print(metric)
#%%
