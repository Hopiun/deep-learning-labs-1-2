from base import *

import keras.models as models
import keras.layers as layers
import keras.regularizers as regs

#region regularizers
class L1L2Regularizer(BaseModel, Constructable[regs.L1L2]):
    l1: float = Field(ge=0, default=0)
    l2: float = Field(ge=0, default=0)

    def construct(self) -> regs.L1L2:
        return regs.L1L2(l1=self.l1, l2=self.l2) # with l1=0: L2; with l2=0: L1

class DenseRegularizers(BaseModel):
    kernel: Optional[L1L2Regularizer] = None
    bias: Optional[L1L2Regularizer] = None
    activity: Optional[L1L2Regularizer] = None

    def kwargs(self) -> dict:
        return {
            "kernel_regularizer": self.kernel.construct() if self.kernel else None,
            "bias_regularizer": self.bias.construct() if self.bias else None,
            "activity_regularizer": self.activity.construct() if self.activity else None,
        }
#endregion

#region layers
class InputLayer(BaseModel, Constructable[layers.InputLayer]):
    shape: Tuple[int, ...]

    def construct(self) -> layers.InputLayer:
        return layers.Input(shape=self.shape)

class RescalingLayer(BaseModel, Constructable[layers.Rescaling]):
    scale: float = 1.0 / 255
    offset: float = 0.0

    def construct(self) -> layers.Rescaling:
        return layers.Rescaling(scale=self.scale, offset=self.offset)

class FlattenLayer(BaseModel, Constructable[layers.Flatten]):
    def construct(self) -> layers.Flatten:
        return layers.Flatten()

class DenseLayer(BaseModel, Constructable[layers.Dense]):
    units: int = Field(ge=1)
    activation: str
    use_bias: bool = False
    regularizers: Optional[DenseRegularizers] = None

    def construct(self) -> layers.Dense:
        extra = self.regularizers.kwargs() if self.regularizers else {}
        return layers.Dense(units=self.units, activation=self.activation, use_bias=self.use_bias, **extra)

class DropoutLayer(BaseModel,Constructable[layers.Dropout]):
    rate: float = Field(ge=0, lt=1)

    def construct(self) -> layers.Dropout:
        return layers.Dropout(rate=self.rate)

class BatchNormalizationLayer(BaseModel, Constructable[layers.BatchNormalization]):
    momentum: Optional[float] = Field(gt=0, lt=1, default=0.99)

    def construct(self) -> layers.BatchNormalization:
        return layers.BatchNormalization(momentum=self.momentum)
#endregion

class Convolutional2DLayer(BaseModel, Constructable[layers.Conv2D]):
    filters: int = Field(gt=0)
    kernel_size: int | Tuple[int, int] = 1
    strides: int | Tuple[int, int] = 1
    padding: Literal["valid", "same"] = "valid"
    activation: str
    use_bias: bool = False
    regularizers: Optional[DenseRegularizers] = None

    def construct(self) -> layers.Convolution2D:
        extra = self.regularizers.kwargs() if self.regularizers else {}
        return layers.Conv2D(filters=self.filters, kernel_size=self.kernel_size, strides=self.strides, padding=self.padding,
            activation=self.activation, use_bias=self.use_bias, **extra)

#region pooling layers
class BasePoolingLayer(BaseModel):
    pool_size: int | Tuple[int, int]
    strides: Optional[int | Tuple[int, int]] = None
    padding: Literal["valid", "same"] = "valid"

class MaxPooling2DLayer(BasePoolingLayer, Constructable[layers.MaxPooling2D]):
    def construct(self) -> layers.MaxPooling2D:
        return layers.MaxPooling2D(pool_size=self.pool_size, strides=self.strides, padding=self.padding)

class AveragePooling2DLayer(BasePoolingLayer, Constructable[layers.AveragePooling2D]):
    def construct(self) -> layers.AveragePooling2D:
        return layers.AveragePooling2D(pool_size=self.pool_size, strides=self.strides, padding=self.padding)

class GlobalAveragePooling2DLayer(BaseModel, Constructable[layers.GlobalAveragePooling2D]):
    def construct(self) -> layers.GlobalAveragePooling2D:
        return layers.GlobalAveragePooling2D()
#endregion

class LayerDispatcher(BaseDispatcher):
    _registry = {
        "input": InputLayer,
        "rescaling": RescalingLayer,
        "flatten": FlattenLayer,
        "dense": DenseLayer,
        "dropout": DropoutLayer,
        "batch_norm": BatchNormalizationLayer,

        # new layers, related to CNN
        "convo_2d": Convolutional2DLayer,
        "maxpool_2d": MaxPooling2DLayer,
        "avgpool_2d": AveragePooling2DLayer,
        "global_avgpool_2d": GlobalAveragePooling2DLayer,
    }

class LayersSetup(RootModel[List[LayerDispatcher]], Constructable[models.Sequential]):
    def construct(self, model=None) -> models.Sequential:
        if model is None:
            model = models.Sequential()
        elif not isinstance(model, models.Sequential):
            model = models.Sequential([model])

        for layer in self.root:
            model.add(layer.construct())
        return model