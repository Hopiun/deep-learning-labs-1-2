import math
import numpy as np
import pandas as pd
import keras
import tensorflow as tf
import matplotlib.pyplot as plt
import yaml
from dataclasses import dataclass

mnist = keras.datasets.mnist

from dataset import *
from transfer import *
from augmentations import *
from layers import *
from compile import *
from process import *

@dataclass
class SupervisedDataset:
    x: np.ndarray | tf.Tensor | tf.data.Dataset
    y: Optional[np.ndarray | tf.Tensor] = None
    val: Optional[tf.data.Dataset] = None

    @property
    def is_tf_dataset(self) -> bool:
        return isinstance(self.x, tf.data.Dataset)

###
# (x_train, y_train), (x_test, y_test) = mnist.load_data()
# x_train, x_test = x_train / 255.0, x_test / 255.0
# train_dataset = SupervisedDataset(x_train, y_train)
# test_dataset = SupervisedDataset(x_test, y_test)

class LearningPipeline(BaseModel):
    dataset: ImagesDatasetSettings
    transfer: Optional[TransferModelSettings] = None
    augmentations: Optional[AugmentationsSetup] = None
    layers: LayersSetup
    compile: CompileSettings
    fit: FitSettings
    evaluate: Optional[EvaluateSettings] = None

    _model: Optional[keras.Model] = PrivateAttr(default=None)

    @classmethod
    def from_yaml(cls, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        return cls(**data)

    def set_model(self, model):
        if model is not None and isinstance(model, keras.Model):
            self._model = model
        else: raise ValueError("Expected keras.Model or keras.Model.Sequential type")

    def load_datasets(self, test_directory=None) -> Tuple[SupervisedDataset, Optional[SupervisedDataset]]:
        loaded = self.dataset.construct()
        if isinstance(loaded, (tuple, list)):
            train_ds, val_ds = loaded
            train_dataset = SupervisedDataset(x=train_ds, val=val_ds)
        else:
            train_dataset = SupervisedDataset(x=loaded)

        test_dir = test_directory or self.dataset.test_directory
        test_dataset = None
        if test_dir is not None:
            test_settings = self.dataset.model_copy(update={
                "directory": test_dir,
                "validation_split": None,
                "subset": None,
                "shuffle": False,
            })
            test_dataset = SupervisedDataset(x=test_settings.construct())

        return train_dataset, test_dataset

    def try_add_augmentations(self):
        if self.augmentations is not None:
            self._model = self.augmentations.construct()

    def try_base_on_model(self):
        if self.transfer is not None:
            self._model = self.transfer.construct(self._model if self.augmentations is not None else None)

    def prepare_model(self, x):
        if self._model is None:
            self.try_add_augmentations()
            self.try_base_on_model()
        self._model = self.layers.construct(self._model)

        if isinstance(x, tf.data.Dataset):
            steps_per_epoch = len(x)
        else:
            n_train = int(len(x) * (1 - self.fit.validation_split))
            steps_per_epoch = math.ceil(n_train / self.fit.batch_size)

        self._model.compile(
            optimizer=self.compile.build_optimizer(steps_per_epoch),
            loss=self.compile.loss.construct(),
            metrics=self.compile.metrics
        )

    def train(self, train_dataset: SupervisedDataset):
        if self._model is None:
            raise ValueError("Model is not prepared. Call prepare_model(x) first.")

        clbks = [callback.construct() for callback in (self.fit.callbacks or [])]


        if train_dataset.is_tf_dataset:
            history = self._model.fit(train_dataset.x, epochs=self.fit.epochs, validation_data=train_dataset.val,
                verbose=self.fit.verbose, callbacks=clbks,)
        else:
            history = self._model.fit(train_dataset.x, train_dataset.y,
                batch_size=self.fit.batch_size,
                epochs=self.fit.epochs,
                validation_split=self.fit.validation_split,
                shuffle=self.fit.shuffle,
                verbose=self.fit.verbose,
                callbacks=clbks)

        return self.report_train(history, self.compile.metrics)

    def report_train(self, history, metrics):
        train_metrics = ['loss'] + [m for m in metrics if m != 'loss']
        val_metrics = ['val_loss'] + [f'val_{m}' if not m.startswith('val_') else m for m in metrics]

        report_data = []
        for t_m, v_m in zip(train_metrics, val_metrics):
            best_val_value = min(history.history[v_m]) if 'loss' in v_m else max(history.history[v_m])
            best_epoch = history.history[v_m].index(best_val_value) + 1

            report_data.append({
                "Metric": v_m,
                "Best Value": best_val_value,
                "At Epoch": best_epoch,
                "Final Train Value": history.history[t_m][-1]
            })

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.plot(history.history['loss'], linewidth=3, label='Train loss')
        ax.plot(history.history['val_loss'], linewidth=3, label='Validation loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True)

        plt.show()

        return pd.DataFrame(report_data)

    def test(self, test_dataset: SupervisedDataset):
        if self._model is None:
            raise ValueError("Model is not prepared/trained. Cannot evaluate.")

        if test_dataset.is_tf_dataset:
            metrics_dict = self._model.evaluate(test_dataset.x, verbose=self.evaluate.verbose, return_dict=True)
        else:
            metrics_dict = self._model.evaluate(test_dataset.x, test_dataset.y,
                batch_size=self.evaluate.batch_size,
                verbose=self.evaluate.verbose,
                return_dict=True)

        return self.report_test(metrics_dict)

    def report_test(self, metrics_dict):
        report_data = [{"Metric": k, "Test Score": v} for k, v in metrics_dict.items()]
        return  pd.DataFrame(report_data)

    def run(self, train_dataset, test_dataset=None):
        self.prepare_model(train_dataset.x)
        train_results = self.train(train_dataset)
        test_results = self.test(test_dataset) if test_dataset is not None else None
        return train_results, test_results