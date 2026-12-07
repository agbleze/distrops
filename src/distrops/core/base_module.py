from abc import ABC, abstractmethod
from typing import ClassVar

from distrops.registry.registry import registry


class BaseTrainer:
    def __init__(self, model, optimizer, loss_fn, device):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device

    def train(self, train_loader):
        raise NotImplementedError("Train method not implemented.")

    def evaluate(self, test_loader):
        raise NotImplementedError("Evaluate method not implemented.")


class DistropsWorkflow(ABC):
    @abstractmethod
    def execute_training_pipeline(self, *args, **kwargs):
        pass


class BaseModule(ABC):
    name = "base_module"
    registry_name: str = "DEFAULT"
    required: ClassVar[list[str]] = ["name", "registry_name"]
    valid_registry_names: ClassVar[list[str]] = ["stable", "experimental"]

    def __init_subclass__(cls):
        super().__init_subclass__()
        for attr in cls.required:
            if not hasattr(cls, attr):
                raise NotImplementedError(
                    f"{cls.__name__} requires definining a '{attr}' class attribute because it is a Subclass of BaseModule."
                )

        if not hasattr(cls, "name"):
            raise NotImplementedError(
                f"Subclassing {cls.__name__} requires definining a 'name' class attribute."
            )
        registry.register_component(cls.name, cls, cls.registry_name)
