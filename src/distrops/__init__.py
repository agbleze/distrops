# read version from installed package

from importlib.metadata import version

from distrops.orchestrator import engine
from distrops.task import (dl_task, 
                           gradient_descent_task, 
                           tabular_task, 
                           train_worker,
                           hugging_face_llm_data_preprocess
                           )

__version__ = version("distrops")