import inspect
from typing import Any

import ray
import torch

from distrops.plugin.plugin import load_plugins
from distrops.registry.registry import registry
from distrops.utils.uri_utils import join_uri, normalize_uri
from distrops.utils.utils import get_expected_arguments, resolve_config_targets
from distrops.utils.validator import validate_pipeline_dag


class ExecutionEngine:
    def __init__(self, config, listeners):
        self.config = config
        self.device = config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.listeners = listeners or []

        _ = registry.get(config.get("data_loader"))


@ray.remote
def _execute_isolated_stage(
    workflow_name: str, execution_context: dict, registry_name="workflows"
) -> dict[str, Any]:
    """
    Executes a single workflow stage inside a dynamically sized ray worker process.
    Loads external plugins and recursively instantiates '_target_' configuration.
    """
    ctx = ray.data.DataContext.get_current()
    ctx.enable_rich_progress_bars = True
    ctx.use_ray_tqdm = False

    NON_TARGET_ROOT_KEYS = {
        "workflows",
        "hpo_bounds",
        "infrastructure",
        "plugins",
        "metrics_queue",
    }
    load_plugins(execution_context.get("plugins", []))
    workflow_cls = registry.get(name_or_path=workflow_name, registry_name=registry_name)
    workflow_instance = (
        workflow_cls() if inspect.isclass(workflow_cls) else workflow_cls
    )
    filtered_context = {
        k: v for k, v in execution_context.items() if k not in NON_TARGET_ROOT_KEYS
    }
    # instantiated_context = resolve_config_targets(execution_context, registry_name=registry_name)
    instantiated_context = resolve_config_targets(
        filtered_context, registry_name=registry_name
    )

    if "metrics_queue" in execution_context:
        instantiated_context["metrics_queue"] = execution_context["metrics_queue"]

    args, kwargs = get_expected_arguments(workflow_instance, instantiated_context)
    output = workflow_instance(*args, **kwargs)

    if not isinstance(output, dict):
        raise TypeError(
            f"Workflow '{workflow_cls.__name__}' must return a dict, got {type(output)}"
        )
    return output


class PipelineOrchestrator:
    def __init__(self, global_config: dict, registry_name: str = "workflows"):
        self.global_config = global_config
        self.registry_name = registry_name
        self.pipeline_state = {**global_config}

        load_plugins(self.global_config.get("plugins", []))

    def run(self, metrics_queue=None, report_fn=None):
        validate_pipeline_dag(self.global_config)

        infra_cfg = self.global_config.get("infrastructure", {})
        storage_path = normalize_uri(infra_cfg.get("storage_path", "./ray_results"))
        exp_name = infra_cfg.get("experiment_name", "distrops_experiment")
        default_ckpt_dir = join_uri(storage_path, exp_name, ".staging_checkpoints")

        workflows = self.global_config.get("workflows", [])
        final_output = {}

        for idx, step_cfg in enumerate(workflows):
            name = step_cfg.get("name")
            step_registry = step_cfg.get("_registry_", self.registry_name)
            params = step_cfg.get("params") or {}
            resources = step_cfg.get("resources") or {"cpu": 1, "gpu": 0.0}

            execution_context = {
                **self.pipeline_state,
                **params,
                "metrics_queue": metrics_queue,
            }

            workflow_cls = registry.get(name, step_registry)
            sig_params = inspect.signature(workflow_cls.__call__).parameters
            if (
                "checkpoint_dir" in sig_params
                and "checkpoint_dir" not in execution_context
            ):
                execution_context["checkpoint_dir"] = default_ckpt_dir

            print(
                f"Launching Stage {idx + 1}/{len(workflows)}: '{name}'",
                f"[Allocated: {resources.get('cpu', 1)} CPU, {resources.get('gpu', 0.0)} GPU]",
            )

            configured_remote_task = _execute_isolated_stage.options(
                num_cpus=resources.get("cpu", 1), num_gpus=resources.get("gpu", 0.0)
            )

            stage_ref = configured_remote_task.remote(
                name, execution_context, step_registry
            )

            if metrics_queue is not None and report_fn is not None:
                while True:
                    ready, _ = ray.wait([stage_ref], timeout=0.5)
                    while not metrics_queue.empty():
                        report_fn(metrics_queue.get_nowait())
                    if ready:
                        break
                while not metrics_queue.empty():
                    report_fn(metrics_queue.get_nowait())
            stage_output = ray.get(stage_ref)
            self.pipeline_state.update(stage_output)
            self.pipeline_state[f"stage_{idx}_{name}"] = stage_output
            final_output = stage_output
        return final_output
