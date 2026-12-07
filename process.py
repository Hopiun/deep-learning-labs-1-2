from base import *

import keras.callbacks as callbacks

#region callbacks
class EarlyStopping(BaseModel, Constructable[callbacks.EarlyStopping]):
    monitor: Literal["val_loss", "val_accuracy", "val_mae", "val_precision"] = "val_loss"
    mode: Literal["min", "max", "auto"] = "auto"
    patience: int = Field(gt=0)
    min_delta: float = Field(gt=0)
    verbose: Literal[0, 1] = 0
    restore_best_weights: bool = False

    def construct(self) -> callbacks.EarlyStopping:
        return callbacks.EarlyStopping(monitor=self.monitor, mode=self.mode, patience=self.patience,
            min_delta=self.min_delta, verbose=self.verbose, restore_best_weights=self.restore_best_weights)

class Checkpoint(BaseModel, Constructable[callbacks.ModelCheckpoint]):
    file_path: str
    monitor: Literal["val_loss", "val_accuracy", "val_mae", "val_precision"] = "val_loss"
    mode: Literal["min", "max", "auto"] = "auto"
    save_best_only: bool = True
    save_weights_only: bool = False
    verbose: Literal[0, 1] = 0

    def construct(self) -> callbacks.ModelCheckpoint:
        return callbacks.ModelCheckpoint(filepath=self.file_path, monitor=self.monitor, mode=self.mode,
            save_best_only=self.save_best_only, save_weights_only=self.save_weights_only, verbose=self.verbose)

class ReduceOnPlateau(BaseModel, Constructable[callbacks.ReduceLROnPlateau]):
    factor: float = Field(gt=0, lt=1, default=0.1)
    patience: int = Field(ge=1, default=5)
    monitor: Literal["val_loss", "val_accuracy", "val_precision"] = "val_loss"
    min_lr: float = Field(ge=0, default=0)

    def construct(self) -> callbacks.ReduceLROnPlateau:
        return callbacks.ReduceLROnPlateau(monitor=self.monitor, factor=self.factor, patience=self.patience,
            min_lr=self.min_lr)
#endregion

class CallbackDispatcher(BaseDispatcher):
    _registry = {"early_stopping": EarlyStopping, "checkpoints": Checkpoint, "reduce_on_plateau": ReduceOnPlateau}

class BaseProcessSettings(BaseModel):
    batch_size: int = Field(ge=1, default=1)
    verbose: str | Literal[0, 1, 2] = "auto"

class FitSettings(BaseProcessSettings):
    epochs: int = Field(ge=1)
    validation_split: float = Field(ge=0, lt=1, default=0.2)
    shuffle: bool = True
    callbacks: Optional[List[CallbackDispatcher]] = None

class EvaluateSettings(BaseProcessSettings):
    pass