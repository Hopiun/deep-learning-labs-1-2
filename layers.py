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
    shape: Tuple[int, Optional[int]] = Field(max_length=2)

    def construct(self) -> layers.InputLayer:
        return layers.Input(shape=self.shape)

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

class LayerDispatcher(BaseDispatcher):
    _registry = {
        "input": InputLayer,
        "flatten": FlattenLayer,
        "dense": DenseLayer,
        "dropout": DropoutLayer,
        "batch_norm": BatchNormalizationLayer
    }

class LayersSetup(RootModel[List[LayerDispatcher]], Constructable[models.Sequential]):
    def construct(self) -> models.Sequential:
        model = models.Sequential()
        for layer in self.root:
            model.add(layer.construct())
        return model