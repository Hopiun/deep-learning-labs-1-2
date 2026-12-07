from base import *

import keras.models as models
import keras.layers as layers

from layers import InputLayer

#region augmentation layers
class RandomFlipLayer(BaseModel, Constructable[layers.RandomFlip]):
    mode: Literal["horizontal", "vertical", "horizontal_and_vertical"] = "horizontal"

    def construct(self) -> layers.RandomFlip:
        return layers.RandomFlip(mode=self.mode)

class RandomRotationLayer(BaseModel, Constructable[layers.RandomRotation]):
    factor: float | Tuple[float, float] = 0.1

    def construct(self) -> layers.RandomRotation:
        return layers.RandomRotation(factor=self.factor)

class RandomZoomLayer(BaseModel, Constructable[layers.RandomZoom]):
    height_factor: float | Tuple[float, float] = 0.1
    width_factor: Optional[float | Tuple[float, float]] = None

    def construct(self) -> layers.RandomZoom:
        return layers.RandomZoom(height_factor=self.height_factor, width_factor=self.width_factor)

class RandomContrastLayer(BaseModel, Constructable[layers.RandomContrast]):
    factor: float | Tuple[float, float] = 0.1

    def construct(self) -> layers.RandomContrast:
        return layers.RandomContrast(factor=self.factor)
#endregion

class AugmentationDispatcher(BaseDispatcher):
    _registry = {
        "input": InputLayer,
        "random_flip": RandomFlipLayer,
        "random_rotation": RandomRotationLayer,
        "random_zoom": RandomZoomLayer,
        "random_contrast": RandomContrastLayer
    }

class AugmentationsSetup(RootModel[List[AugmentationDispatcher]], Constructable[models.Sequential]):
    def construct(self) -> models.Sequential:
        model = models.Sequential()

        for augmentation in self.root:
            model.add(augmentation.construct())
        return model