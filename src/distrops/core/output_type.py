from typing import TypedDict



class DataPrepOutput(TypedDict):
    train_data_path: str
    test_data_path: str
    
    
class TrainingOutput(TypedDict):
    checkpoint_path: str
    eval_loss: float
    eval_accuracy: float
    
class OptimizationOutput(TypedDict):
    quantized_model_path: str
    compression_ratio: float

