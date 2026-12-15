from base import *

import keras
import keras.applications as apps
import keras.layers as layers

_MODEL_REGISTRY = {
    "mobilenet_v2": apps.MobileNetV2,
    "efficientnet_b0": apps.EfficientNetB0,
    "resnet50": apps.ResNet50,
    "vgg16": apps.VGG16,
}

class TransferModelSettings(BaseModel, Constructable[keras.Model]):
    model_name: Literal["mobilenet_v2", "efficientnet_b0", "resnet50", "vgg16"]
    weights: Optional[str] = "imagenet"
    include_top: bool = False
    input_shape: Optional[Tuple[int, int, int]] = None
    pooling: Optional[Literal["avg", "max"]] = None

    trainable: bool = False
    unfreeze_last_n: int = Field(ge=0, default=0)
    freeze_batch_norm: bool = True

    def construct(self, model=None) -> keras.Model:
        builder = _MODEL_REGISTRY[self.model_name]

        base_model = builder(
            weights=self.weights,
            include_top=self.include_top,
            input_shape=self.input_shape,
            pooling=self.pooling,
        )

        if not self.trainable:
            base_model.trainable = False
        else:
            base_model.trainable = True
            if self.unfreeze_last_n > 0:
                for layer in base_model.layers[:-self.unfreeze_last_n]:
                    layer.trainable = False
            if self.freeze_batch_norm:
                for layer in base_model.layers:
                    if isinstance(layer, layers.BatchNormalization):
                        layer.trainable = False
        if model is None:
            return base_model
        model.add(base_model)
        return model