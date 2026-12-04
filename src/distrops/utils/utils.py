import functools
import inspect
from typing import Any

import evaluate
import numpy as np
import torch
import yaml
import ray
from distrops.registry.registry import registry


def tokenize_batch(batch, tokenizer, device):
    text = batch["text"]
    label = batch["labels"]
    text = text.tolist() if isinstance(text, np.ndarray) else text
    token = tokenizer(text, max_length=128, truncation=True, 
                    padding="longest", 
                    return_tensors="pt"
                    )
    token["labels"] = torch.tensor(label, dtype=torch.long)
    token = {k: v.to(device) for k,v in token.items()}
    return token

def compute_metric(eval_pred, metric_name):
    metric = evaluate.load(metric_name)
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    return metric.compute(predictions=preds, references=labels)


def load_config_file(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def get_expected_arguments(func, config):
    signature = inspect.signature(func)

    positional_args = []
    keyword_kwargs = {}

    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )

    pos_only_vals = [
        config[name]
        for name, param in signature.parameters.items()
        if param.kind == inspect.Parameter.POSITIONAL_ONLY and name in config
    ]

    kw_vals = {
        k: v
        for k, v in config.items()
        if (
            (k in signature.parameters and signature.parameters[k].kind != inspect.Parameter.POSITIONAL_ONLY)
            or (k not in signature.parameters and has_var_keyword)
        )
    }

    bound_args = signature.bind_partial(*pos_only_vals, **kw_vals)

    for param_name, param in signature.parameters.items():
        if param_name not in bound_args.arguments:
            if param.default != inspect.Parameter.empty:
                bound_args.arguments[param_name] = param.default

    for param_name, value in bound_args.arguments.items():
        param = signature.parameters.get(param_name)
        if param is None:
            keyword_kwargs[param_name] = value
            continue

        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            positional_args.append(value)
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            if isinstance(value, (list, tuple)):
                positional_args.extend(value)
            else:
                positional_args.append(value)
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            if isinstance(value, dict):
                keyword_kwargs.update(value)
        else:
            keyword_kwargs[param_name] = value

    return tuple(positional_args), keyword_kwargs


def resolve_config_targets(config_node: Any, registry_name: str = "components") -> Any:
    if isinstance(config_node, dict):
        resolved_dict = {
            k: resolve_config_targets(v, registry_name=k)
            for k,v in config_node.items()
        }
        
        if "_target_" in resolved_dict:
            target_name = resolved_dict.pop("_target_")
            is_partial = resolved_dict.pop("_partial_", False)
            
            callable_obj = registry.get(registry_name=registry_name, name_or_path=target_name)
            args, kwargs = get_expected_arguments(callable_obj, resolved_dict)
            
            if is_partial:
                return functools.partial(callable_obj, *args, **kwargs)
            
            return callable_obj(*args, **kwargs)
        return resolved_dict
    
    if isinstance(config_node, list):
        return [resolve_config_targets(item, registry_name) for item in config_node]
    return config_node


def init_ray_cluster(infra_config) -> None:
    working_dir = infra_config.get("working_dir")
    temp_dir = infra_config.get("temp_dir")
    spill_dir = infra_config.get("directory_path")
    
    ray.init(ignore_reinit_error=True,
             _temp_dir=temp_dir,
             object_spilling_directory=spill_dir,
             runtime_env={"working_dir": working_dir} if working_dir else None
             )
    
    
class PipelineValidationError(Exception):
    pass