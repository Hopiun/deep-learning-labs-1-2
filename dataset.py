from pathlib import Path
from base import *

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent

class ImagesDatasetSettings(BaseModel, Constructable[Any]):
    directory: str
    test_directory: Optional[str] = None
    labels: Literal["inferred", None] = "inferred"
    label_mode: Optional[Literal["int", "categorical", "binary"]] = "int"
    class_names: Optional[List[str]] = None
    color_mode: Literal["grayscale", "rgb", "rgba"] = "rgb"
    batch_size: Optional[int] = Field(ge=1, default=32)
    image_size: Tuple[int, int]
    shuffle: bool = True
    seed: Optional[int] = None
    validation_split: Optional[float] = Field(gt=0, lt=1, default=None)
    subset: Optional[Literal["training", "validation", "both"]] = None

    def construct(self):
        dir_path = Path(self.directory)
        if not dir_path.is_absolute():
            dir_path = PROJECT_ROOT / dir_path

        return tf.keras.utils.image_dataset_from_directory(
            directory=str(dir_path),
            labels=self.labels,
            label_mode=self.label_mode,
            class_names=self.class_names,
            color_mode=self.color_mode,
            batch_size=self.batch_size,
            image_size=self.image_size,
            shuffle=self.shuffle,
            seed=self.seed,
            validation_split=self.validation_split,
            subset=self.subset,
        )
