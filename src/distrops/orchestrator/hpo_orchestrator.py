import copy
import os
import shutil
from typing import Any

import ray
from ray import tune
from ray.tune import Checkpoint, CheckpointConfig, RunConfig
from ray.tune.logger import TBXLoggerCallback
from ray.util.queue import Queue as RayQueue

from distrops.callbacks.callback_utils import BestTrialOnlyCheckpointCallback
from distrops.orchestrator.engine import PipelineOrchestrator
from distrops.plugin.plugin import load_plugins
from distrops.utils.validator import validate_pipeline_dag
from distrops.utils.utils import (load_config_file, 
                                  resolve_config_targets, 
                                  init_ray_cluster,
                                  get_expected_arguments
                                  )
from distrops.utils.config_utils import (extract_flat_search_space
                                        )
    

def _run_hpo_trial(sampled_params: dict[str, Any], base_config: dict[str, Any]) -> None:
    """
    Ray Tune trainable wrapper. Executes the entire multi-stage DAG for one
    sampled hyperparameter configuration and reports final metrics back to Tune.
    """
    trial_config = _apply_sampled_params(base_config, sampled_params)
    orchestrator = PipelineOrchestrator(trial_config)
    metrics_queue = RayQueue()
    reported_intermediate = False
    
    def _report_live_with_checkpoint(metrics: dict[str, Any]) -> None:
        nonlocal reported_intermediate
        ckpt_path = metrics.get("checkpoint_point")
        if ckpt_path and os.path.exists(ckpt_path):
            ckpt_dir = os.path.dirname(ckpt_path)
            tune_ckpt = Checkpoint.from_directory(ckpt_dir)
            tune.report(metrics, checkpoint=tune_ckpt)
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        else:
            tune.report(metrics)
        reported_intermediate = True        
    
    final_metrics = orchestrator.run(metrics_queue=metrics_queue, report_fn=_report_live_with_checkpoint)
    if not reported_intermediate:
        _report_live_with_checkpoint(final_metrics)


def _apply_sampled_params(base_config: dict, sampled_params: dict):
    """Injects flat dot-path sampled values back into a deep copy of base_config."""
    merged = copy.deepcopy(base_config)
    for dot_path, value in sampled_params.items():
        parts = dot_path.split(".")
        curr = merged
        for part in parts[:-1]:
            curr = curr[int(part)] if isinstance(curr, list) else curr[part]
        last = parts[-1]
        if isinstance(curr, list):
            curr[int(last)] = value
        else:
            curr[last] = value
    return merged
        
    

def train_hyperparameter_search(config_path: str):
    raw_config = load_config_file(config_path=config_path)
    infra_config = raw_config.get("infrastructure", {})
    hpo_config = raw_config.get("hpo_bounds", {})
    
    callbacks = [TBXLoggerCallback()]
        
    load_plugins(raw_config.get("plugins", []))
    validate_pipeline_dag(raw_config)
    
    param_search_space = extract_flat_search_space(copy.deepcopy(raw_config))
    if not param_search_space:
        raise ValueError("No '_search_space_: true' blocks found in configuration for HPO sweep."
                        )
        
    sampled_values = {k: v.sample() if hasattr(v, "sample") else v 
                        for k, v in param_search_space.items()
                    }
    sampled_config = _apply_sampled_params(raw_config, sampled_values)
    validate_pipeline_dag(sampled_config)
        
    storage_path = infra_config.get("storage_path", "./raw-results")
    os.makedirs(storage_path, exist_ok=True)
    run_config_name = infra_config.get("experiment_name", "distrops_dag_hpo")
    
    init_ray_cluster(infra_config)
    
    metric = hpo_config.get("metric", "eval_loss")
    mode = hpo_config.get("mode", "min")
    
    if hpo_config.get("keep_best_trial_only", True):
        callbacks.append(BestTrialOnlyCheckpointCallback(metric=metric, mode=mode))
    
    search_alg_cfg = hpo_config.get("search_alg")
    search_alg = resolve_config_targets(search_alg_cfg) if search_alg_cfg else None
    
    scheduler_cfg = hpo_config.get("scheduler")
    scheduler = resolve_config_targets(scheduler_cfg) if scheduler_cfg else None
    
    workflows = raw_config.get("workflows", [])
    max_stage_cpu = max((step.get("resources", {}).get("cpu", 1) for step in workflows),
                        default=1
                        )
    max_stage_gpu = max((step.get("resources", {}).get("gpu", 0.0) for step in workflows),
                        default=0.0
                        )
    
    coordinator_bundle = {"CPU": infra_config.get("trial_cpu", 1),
                            "GPU": infra_config.get("trial_gpu", 0.0)
                        }
    stage_worker_bundle = {"CPU": max_stage_cpu, "GPU": max_stage_gpu}
    trial_placement_group = tune.PlacementGroupFactory([coordinator_bundle, stage_worker_bundle])
    
    trainable_with_config = tune.with_parameters(_run_hpo_trial, base_config=raw_config)
    
    tuner = tune.Tuner(trainable=tune.with_resources(trainable=trainable_with_config, 
                                                     resources=trial_placement_group
                                                     ),
                       tune_config=tune.TuneConfig(metric=metric,
                                                   mode=mode,
                                                   scheduler=scheduler,
                                                   num_samples=hpo_config.get("num_samples", 10),
                                                   search_alg=search_alg
                                                   ),
                       run_config=RunConfig(name=run_config_name,
                                            storage_path=storage_path,
                                            callbacks=callbacks,
                                            checkpoint_config=CheckpointConfig(
                                                num_to_keep=1,
                                                checkpoint_score_attribute=metric,
                                                checkpoint_score_order=mode,
                                            ),
                                            ),
                       param_space=param_search_space
                        )
    
    print("Launching Distributed DAG Hyperparameter Sweep...")
    results = tuner.fit()
    
    best_result = results.get_best_result(metric=metric, mode=mode)
    print(f"Best {metric}: {best_result.metrics.get(metric)}")
    print(f"Best Metrics Summary: {best_result.metrics}")
    if best_result.checkpoint:
        print(f"Best Checkpoint Path: {best_result.checkpoint.path}")
    return results, best_result
  