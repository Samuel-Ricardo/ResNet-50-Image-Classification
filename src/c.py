#%%


import numpy as np
from easydict import EasyDict as edict

import mindspore
import mindspore.dataset as ds
from mindspore.dataset.vision import c_transforms as vision
from mindspore import context, Tensor
from mindspore.train import Model
from mindspore.nn.optim.momentum import Momentum
import mindspore.nn as nn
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
    'test_path': 'flowers/flower_photos_test',
    'HEIGHT': 224,
    'WIDTH': 224,
    '_R_MEAN': 123.68,
    '_G_MEAN': 116.78,
    '_B_MEAN': 103.94,
    '_R_STD': 1,
    '_G_STD': 1,
    '_B_STD': 1,
    '_RESIZE_SIDE_MIN': 256,
    'batch_size': 32,
    'num_class': 5,
    'loss_scale_num': 1024,
})
#%%


#%%

def read_data_test(path, config):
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
    channelswap_op = vision.HWC2CHW()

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

    dataset = dataset.batch(1, drop_remainder=True)
    dataset = dataset.repeat(1)
    dataset.map_model = 4
    return dataset
#%%


#%%

net = resnet50(class_num=cfg.num_class)


TRAINED_CKPT = "./model_resnet/resnet-ai-5_113.ckpt"

param_dict = load_checkpoint(TRAINED_CKPT)
load_param_into_net(net, param_dict)


loss = nn.SoftmaxCrossEntropyWithLogits(
    sparse=True,
    reduction="mean"
)

lr = [0.001] * 113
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

de_test = read_data_test(cfg.test_path, cfg)
#%%


#%%


class_names = {
    0: 'daisy',
    1: 'dandelion',
    2: 'roses',
    3: 'sunflowers',
    4: 'tulips'
}

for i in range(10):
    test_ = de_test.create_dict_iterator().__next__()
    test = Tensor(test_['image'], mindspore.float32)


    predictions = model.predict(test)
    predictions = predictions.asnumpy()
    true_label = test_['label'].asnumpy()


    p_np = predictions[0, :]
    pre_label = np.argmax(p_np)

    print(
        'Prediction result of the ' + str(i) + '-th sample: ',
        class_names[pre_label],
        ' Actual result: ',
        class_names[true_label[0]]
    )
#%%
