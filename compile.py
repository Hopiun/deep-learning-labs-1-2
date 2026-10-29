from base import *

import keras.optimizers as optimizers
import keras.optimizers.schedules as schedules
import keras.callbacks as callbacks
import keras.losses as losses

#region optimizers classes
class Sgd(BaseModel, Constructable[optimizers.SGD]):
    momentum: float = Field(ge=0, lt=1, default=0)
    nesterov: bool = False

    def construct(self, learning_rate) -> optimizers.SGD:
        return optimizers.SGD(learning_rate=learning_rate, momentum=self.momentum, nesterov=self.nesterov)

class Adam(BaseModel, Constructable[optimizers.Adam]):
    beta_1: float = Field(gt=0, lt=1, default=0.9)
    beta_2: float = Field(gt=0, lt=1, default=0.999)
    epsilon: float = Field(gt=0, default=1e-7)
    amsgrad: bool = False

    def construct(self, learning_rate) -> optimizers.Adam:
        return optimizers.Adam(learning_rate=learning_rate, beta_1=self.beta_1, beta_2=self.beta_2,
            epsilon=self.epsilon, amsgrad=self.amsgrad)

class Adagrad(BaseModel, Constructable[optimizers.Adagrad]):
    initial_accumulator_value: float = Field(ge=0, default=0.1)
    epsilon: float = Field(gt=0, default=1e-7)

    def construct(self, learning_rate) -> optimizers.Adagrad:
        return optimizers.Adagrad(learning_rate=learning_rate,
            initial_accumulator_value=self.initial_accumulator_value, epsilon=self.epsilon)

class Adadelta(BaseModel,Constructable[optimizers.Adadelta]):
    rho: float = Field(gt=0, lt=1, default=0.95)
    epsilon: float = Field(gt=0, default=1e-7)

    def construct(self, learning_rate) -> optimizers.Adadelta:
        return optimizers.Adadelta(learning_rate=learning_rate, rho=self.rho, epsilon=self.epsilon)

class RMSprop(BaseModel,Constructable[optimizers.RMSprop]):
    rho: float = Field(gt=0, lt=1, default=0.9)
    momentum: float = Field(ge=0, lt=1, default=0)
    epsilon: float = Field(gt=0, default=1e-7)
    centered: bool = False

    def construct(self, learning_rate) -> optimizers.RMSprop:
        return optimizers.RMSprop(learning_rate=learning_rate, rho=self.rho, momentum=self.momentum,
            epsilon=self.epsilon, centered=self.centered)
#endregion

class OptimizerDispatcher(BaseDispatcher):
    _registry = {
        "sgd": Sgd,
        "adam": Adam,
        "adagrad": Adagrad,
        "adadelta": Adadelta,
        "rmsprop": RMSprop
    }

#region learning rate schedulers
class BaseLearningRate(BaseModel):
    initial: float = Field(gt=0)

    def callback(self) -> Optional[callbacks.Callback]:
        return None

class StepDecay(BaseLearningRate, Constructable[schedules.LearningRateSchedule]):
    factor: float = Field(gt=0, lt=1, default=0.5)
    every_epochs: int = Field(ge=1)

    def construct(self, steps_per_epoch: int) -> schedules.LearningRateSchedule:
        total_steps = self.every_epochs * steps_per_epoch
        return schedules.ExponentialDecay(self.initial, decay_steps=total_steps, decay_rate=self.factor, staircase=True)

class ExponentialDecay(BaseLearningRate, Constructable[schedules.LearningRateSchedule]):
    factor: float = Field(gt=0, lt=1, default=0.5)
    every_epochs: int = Field(ge=1)
    staircase: bool = False

    def construct(self, steps_per_epoch: int) -> schedules.LearningRateSchedule:
        total_steps = self.every_epochs * steps_per_epoch
        return schedules.ExponentialDecay(self.initial, decay_steps=total_steps, decay_rate=self.factor,
            staircase=self.staircase)

class LinearDecay(BaseLearningRate, Constructable[schedules.LearningRateSchedule]):
    end_learning_rate: float = 0.0
    decay_epochs: int = Field(ge=1)

    def construct(self, steps_per_epoch: int) -> schedules.LearningRateSchedule:
        total_steps = self.decay_epochs * steps_per_epoch
        return schedules.PolynomialDecay(initial_learning_rate=self.initial, end_learning_rate=self.end_learning_rate,
            decay_steps=total_steps, power=1.0)

class CosineDecay(BaseLearningRate, Constructable[schedules.LearningRateSchedule]):
    decay_epochs: int = Field(ge=1)
    alpha: float = Field(default=0.0, ge=0.0, le=1.0)  # minimal portion from initial_learning_rate

    def construct(self, steps_per_epoch: int) -> schedules.LearningRateSchedule:
        total_steps = self.decay_epochs * steps_per_epoch
        return schedules.CosineDecay(initial_learning_rate=self.initial, decay_steps=total_steps, alpha=self.alpha)
#endregion

class LearningRateDispatcher(BaseDispatcher):
    _registry = {
        "step_decay": StepDecay,
        "exponential_decay": ExponentialDecay,
        "linear_decay": LinearDecay,
        "cosine_decay": CosineDecay,
    }

#region Loss functions
class BaseCrossEntropy(BaseModel):
    from_logits: bool = False
    smoothing: float = Field(ge=0, le=1, default=0)
    axis: int = Field(ge=-1, default=-1)

class BinaryCrossentropy(BaseCrossEntropy, Constructable[losses.BinaryCrossentropy]):
    def construct(self) -> losses.BinaryCrossentropy:
        return losses.BinaryCrossentropy(from_logits=self.from_logits, label_smoothing=self.smoothing, axis=self.axis)

class CategoricalCrossentropy(BaseCrossEntropy, Constructable[losses.CategoricalCrossentropy]):
    def construct(self) -> losses.CategoricalCrossentropy:
        return losses.CategoricalCrossentropy(from_logits=self.from_logits, label_smoothing=self.smoothing, axis=self.axis)

class SparseCategoricalCrossentropy(BaseCrossEntropy, Constructable[losses.SparseCategoricalCrossentropy]):
    def construct(self) -> losses.SparseCategoricalCrossentropy:
        return losses.SparseCategoricalCrossentropy(from_logits=self.from_logits, axis=self.axis)
#endregion

class LossFunctionDispatcher(BaseDispatcher):
    _registry = {
        "binary_crossentropy": BinaryCrossentropy,
        "categorical_crossentropy": CategoricalCrossentropy,
        "sparse_categorical_crossentropy": SparseCategoricalCrossentropy
    }

class CompileSettings(BaseModel):
    optimizer: OptimizerDispatcher
    learning_rate: float | LearningRateDispatcher
    loss: LossFunctionDispatcher
    metrics: List[Literal["accuracy", "precision", "recall"]] = ["accuracy"]

    def build_optimizer(self, steps_per_epoch: int) -> optimizers.Optimizer:
        lr = self.learning_rate
        if not isinstance(lr, float):
            lr = lr.construct(steps_per_epoch)
        return self.optimizer.construct(lr)