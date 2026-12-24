# read version from installed package

from importlib.metadata import version

from distrops.orchestrator import engine
from distrops.task import (
    gradient_descent_task,
    hugging_face_llm_data_preprocess
)

__version__ = version("distrops")

__all__ = [
    "__version__",
    "engine",
    "gradient_descent_task",
    "hugging_face_llm_data_preprocess",
]
