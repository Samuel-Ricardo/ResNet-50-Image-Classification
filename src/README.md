# Dados do Lab 7 - Flower Photos

Baixe os datasets de flores necessarios:

**Train:** https://ascend-professional-construction-dataset.obs.myhuaweicloud.com/deep-learning/flower_photos_train.zip

**Test:** https://ascend-professional-construction-dataset.obs.myhuaweicloud.com/deep-learning/flower_photos_test.zip

Extraia os zips nesta pasta para que a estrutura fique:

```
flowers/
  flower_photos_train/
    daisy/
    dandelion/
    roses/
    sunflowers/
    tulips/
    LICENSE.txt
  flower_photos_test/
    daisy/
    dandelion/
    roses/
    sunflowers/
    tulips/
    LICENSE.txt
```

## Modelo Pre-treinado

Crie a pasta `model_resnet/` e baixe:
https://download.mindspore.cn/models/r1.7/resnet50_ascend_v170_imagenet2012_official_cv_top1acc76.97_top5acc93.44.ckpt

Salve como:
```
model_resnet/resnet50_ascend_v170_imagenet2012_official_cv_top1acc76.97_top5acc93.44.ckpt
```
