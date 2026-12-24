# read version from installed package

from importlib.metadata import version

from distrops.orchestrator import engine
from distrops.task import (
#    dl_task,
    gradient_descent_task,
    hugging_face_llm_data_preprocess,
#    tabular_task,
#    train_worker,
)

__version__ = version("distrops")

__all__ = [
    "__version__",
#    "dl_task",
    "engine",
    "gradient_descent_task",
    "hugging_face_llm_data_preprocess",
#    "tabular_task",
#    "train_worker",
]
