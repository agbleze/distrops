
import ray
from typing import Any
from distrops.registry.registry import registry
from distrops.utils.utils import get_expected_arguments, PipelineValidationError


def resolve_search_spaces(node: Any, registry_name: str = "components"):
    """
    Runs on the Driver before tuner.fit().
    Instantiates any '_target_' block marked with '_search_space_: true'
    (or registered under 'distributions'), leaving runtime '_target_' blocks
    (models, optimizers, losses) untouched for the Ray workers.
    """
    if isinstance(node, dict):
        resolved = {k: resolve_search_spaces(v, registry_name=k) for k,v in node.items()}
        
        if "_target_" in resolved and resolved.get("_search_space_", False):
            target_name = resolved.pop("_target_")
            resolved.pop("_search_space_", None)
            registry_name = resolved.pop("_registry_", registry_name)
            
            dist_fn = registry.get(name_or_path=target_name, registry_name=registry_name)
            args, kwargs = get_expected_arguments(dist_fn, resolved)
            return dist_fn(*args, **kwargs)
        return resolved
    if isinstance(node, list):
        return [resolve_search_spaces(item) for item in node]
    return node


 
def extract_flat_search_space(node: Any, prefix: str = "", registry_name = None) -> dict:
    """
    Walks the config tree, instantiates any '_target_' + '_search_space_: true' block,
    and returns a flat dictionary keyed by dot-separated string paths (e.g., 'workflows.0.params.lr')
    so search algorithms like OptunaSearch always receive string-only path keys.
    """
    flat_space = {}
   
    if isinstance(node, dict):
        if "_target_" in node and bool(node.get("_search_space_", False)):
            cfg_copy = dict(node)
            target_name = cfg_copy.pop("_target_")
            cfg_copy.pop("_search_space_", None)
            registry_name = cfg_copy.pop("_registry_", registry_name)
            
            dist_fn = registry.get(name_or_path=target_name, registry_name=registry_name)
            args, kwargs = get_expected_arguments(dist_fn, cfg_copy)
            flat_space[prefix] = dist_fn(*args, **kwargs)
            return flat_space
        
        for k, v in node.items():
            child_prefix = f"{prefix}.{k}" if prefix else str(k)
            flat_space.update(
                extract_flat_search_space(v, prefix=child_prefix, registry_name=str(k))
            )
            
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            child_prefix = f"{prefix}.{idx}" if prefix else str(idx)
            flat_space.update(
                extract_flat_search_space(item, prefix=child_prefix, registry_name=registry_name)
            )
    return flat_space
            
            
    
def _extract_sample_config_for_validation(node: Any):
    """
    Replaces {'_tune_': ...} blocks with a concrete sample value so dry-run
    DAG validation can verify all signatures upfront on the driver.
    """
    if isinstance(node, dict):
        if "_tune_" in node:
            dist_type = node["_tune_"]
            if dist_type == "choice":
                return node["values"][0]
            return node["min"]
        return {k: _extract_sample_config_for_validation(v) for k,v in node.items()}
    
    if isinstance(node, list):
        return [_extract_sample_config_for_validation(item) for item in node]
    
    return node



def _sample_resolved_search_spaces(node: Any) -> Any:
    """
    Walks a config tree where '_search_space_: true' blocks have been instantiated
    into Ray Tune Domain objects, calling '.sample()' to produce concrete values for
    upfront dry-run DAG validation.
    """
    if hasattr(node, "sample") and callable(node.sample):
        return node.sample()
    
    if isinstance(node, dict):
        if list(node.keys()) == ["grid_search"] and isinstance(node["grid_search"], list):
            return node["grid_search"]
        return {k: _sample_resolved_search_spaces(v) for k,v in node.items()}
    
    if isinstance(node, list):
        return [_sample_resolved_search_spaces(item) for item in node]
    return node



def assert_no_search_spaces(node: Any, path: str = "") -> None:
    if isinstance(node, dict):
        if node.get("_search_space_") is True:
            print(f"node: {node}")
            raise PipelineValidationError(f"Found `_search_space_: true` at '{path}'. "
                                        "`distrops train` requires concrete parameter values (e.g., `lr: 1.0e-4`). "
                                        "Either replace search spaces with concrete values or run `distrops hpo`."
                                        )
        for k, v in node.items():
            assert_no_search_spaces(v, path=f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            assert_no_search_spaces(item, path=f"{path}.{idx}" if path else str(idx))
            
