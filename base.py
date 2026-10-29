from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Dict, List, Tuple, Any, Optional, Literal, ClassVar
from pydantic import BaseModel, Field, RootModel, PrivateAttr, model_validator, ConfigDict

T = TypeVar('T')

class Constructable(ABC, Generic[T]):
    @abstractmethod
    def construct(self, *args: Any, **kwargs: Any) -> T:
        pass

class BaseDispatcher(RootModel[Any]):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    root: Any
    _registry: ClassVar[Dict[str, type]] = {}

    @model_validator(mode="before")
    @classmethod
    def _dispatch(cls, data: Any) -> Any:
        if isinstance(data, Constructable):
            return data
        if isinstance(data, str):
            data = { data: {} }
        if not isinstance(data, dict) or len(data) != 1:
            raise ValueError("Expected exactly 1 key")
        key, params = next(iter(data.items()))
        target = cls._registry.get(key)
        if target is None:
            raise ValueError(f"Unknown type '{key}', expected one of {list(cls._registry)}")
        return target(**(params or {}))

    def construct(self, *args: Any, **kwargs: Any) -> Any:
        return self.root.construct(*args, **kwargs)
