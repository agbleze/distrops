import functools
import os
import sys
import textwrap
from collections.abc import Callable
from typing import Any, TypedDict

import pandas as pd
import pytest
import ray
import torch
import yaml
from ray import cloudpickle, tune
from ray.util.queue import Queue as RayQueue

from distrops.driver.cli import main
from distrops.orchestrator.engine import PipelineOrchestrator
from distrops.orchestrator.hpo_orchestrator import train_hyperparameter_search
from distrops.orchestrator.train_orchestrator import run_single_train
from distrops.registry.registry import registry
from distrops.task.gradient_descent_task import GradientDescentTask
from distrops.task.hugging_face_llm_data_preprocess import _DatasetPrepCoordinator
from distrops.utils.config_utils import (
    _sample_resolved_search_spaces,
    resolve_search_spaces,
)
from distrops.utils.utils import (
    PipelineValidationError,
    get_expected_arguments,
    resolve_config_targets,
)
from distrops.utils.validator import validate_pipeline_dag

cloudpickle.register_pickle_by_value(sys.modules[__name__])


class MockPrepOutput(TypedDict):
    processed_uri: str
    input_dim: int
    num_classes: int


class MockTrainOutput(TypedDict):
    final_score: float
    optimizer_lr: float


@registry.register(registry_name="raw_features", name="custom_scaled_choice")
def custom_scaled_choice(base_values: list, multiplier: int = 2):
    """Custom researcher search space prior registered under the parameter's category."""
    return tune.choice([v * multiplier for v in base_values])


@registry.register(registry_name="workflows", name="untyped_dict_prep")
def untyped_dict_prep(seed_val: int = 7) -> dict[str, Any]:
    return {"dynamic_key": seed_val * 2}


@registry.register(registry_name="workflows", name="downstream_consumer")
def downstream_consumer(dynamic_key: int) -> dict:
    return {"consumed_val": dynamic_key + 1}


@registry.register(registry_name="workflows", name="broken_return_workflow")
def broken_return_workflow():
    return "not_a_dict"


@registry.register(registry_name="custom_tasks", name="custom_namespace_step")
class CustomNamespaceTask:
    def __call__(self, multiplier: int = 3) -> dict:
        return {"custom_task_result": multiplier * 10}


@registry.register(registry_name="workflows", name="multi_epoch_streaming_task")
class MultiEpochStreamingTask:
    def __call__(self, epochs: int = 3, metrics_queue=None) -> dict:
        for ep in range(epochs):
            if metrics_queue is not None:
                metrics_queue.put(
                    {"eval_loss": 1.0 / (ep + 1), "eval_accuracy": 0.5 + 0.1 * ep}
                )
        return {"eval_loss": 1.0 / epochs, "eval_accuracy": 0.5 + 0.1 * (epochs - 1)}


@registry.register(name="adam", registry_name="optimizer")
class MockAdam:
    def __call__():
        return torch.optim.Adam


@registry.register(name="mock_prep", registry_name="workflows")
class MockPrepWorkflow:
    def __call__(
        self, raw_uri: str, raw_features: int = 8, num_classes: int = 3, scale: int = 4
    ) -> MockPrepOutput:
        return {
            "processed_uri": f"{raw_uri}_scaled_{scale}",
            "input_dim": raw_features,
            "num_classes": num_classes,
        }


@registry.register(name="mock_train", registry_name="workflows")
class MockTrainWorkflow:
    def __call__(
        self,
        processed_uri: str,
        input_dim: int,
        num_classes: int,
        loss: torch.nn.Module,
        optimizer: Callable,
        lr=0.01,
    ) -> MockTrainOutput:

        # loss_cls = torch.nn.CrossEntropyLoss
        # opt_cls = registry.get(optimizer, registry_name="optimizer")

        assert isinstance(loss, torch.nn.CrossEntropyLoss)
        assert isinstance(optimizer, functools.partial)

        model = torch.nn.Linear(input_dim, num_classes)
        opt = optimizer(model.parameters())
        assert isinstance(opt, torch.optim.SGD)

        x = torch.randn(4, input_dim)
        y = torch.randint(0, num_classes, (4,))
        opt.zero_grad()
        out = model(x)
        loss_val = loss(out, y)
        loss_val.backward()
        opt.step()

        assert processed_uri.endswith("_scaled_4")

        return {
            "final_loss": float(loss_val.item()),
            "optimizer_lr": float(opt.param_groups[0]["lr"]),
        }


def test_recursive_resolve_config_targets_nested_and_partial():
    nested_cfg = {
        "criterion": {"_target_": "torch.nn.CrossEntropyLoss", "label_smoothing": 0.15},
        "opt_factory": {
            "_target_": "torch.optim.AdamW",
            "_partial_": True,
            "lr": 1e-4,
            "weight_decay": 0.05,
        },
        "plain_string": "data.csv",
    }
    resolved = resolve_config_targets(nested_cfg)

    assert isinstance(resolved["criterion"], torch.nn.CrossEntropyLoss)
    assert resolved["criterion"].label_smoothing == 0.15
    assert isinstance(resolved["opt_factory"], functools.partial)
    assert resolved["plain_string"] == "data.csv"

    dummy_model = torch.nn.Linear(4, 2)
    opt = resolved["opt_factory"](dummy_model.parameters())
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["lr"] == 1e-4


def test_dot_path_component_resolution():
    ce_cls = registry.get(
        name_or_path="torch.nn.CrossEntropyLoss", registry_name="loss"
    )
    assert ce_cls is torch.nn.CrossEntropyLoss


def test_registered_component_resolution():
    opt_cls = registry.get(name_or_path="adam", registry_name="optimizer")
    assert opt_cls is not None


def test_dag_validation_passes_with_dot_paths_and_typed_dict():
    valid_config = {
        "workflows": [
            {"name": "mock_prep", "params": {"raw_uri": "s3://bucket/data"}},
            {
                "name": "mock_train",
                "params": {
                    "optimizer": {
                        "_target_": "torch.optim.SGD",
                        "_partial_": True,
                        "lr": 0.05,
                    },
                    "loss": {"_target_": "torch.nn.CrossEntropyLoss"},
                },
            },
        ]
    }
    assert validate_pipeline_dag(valid_config) is True


def test_dag_validation_catches_missing_args_on_dot_path_class():
    broken_dot_path_config = {
        "workflows": [
            {"name": "mock_prep", "params": {"raw_uri": "s3://bucket/data"}},
            {
                "name": "mock_train",
                "params": {
                    "loss": {"_target_": "torch.nn.CrossEntropyLoss"},
                    # "optimizer": {"_target_": "torch.optim.SGD",
                    #               #"_partial_": True,
                    #               },
                    "models": {
                        "_target_": "torch.nn.Linear",
                        "in_features": 10,
                        # "model_name": "microsoft/deberta-v3-small",
                    },
                    # lr intentionally omitted
                },
            },
        ]
    }

    with pytest.raises(
        PipelineValidationError, match=r"Missing required arguments \['out_features'\]"
    ):
        validate_pipeline_dag(broken_dot_path_config)


def test_dag_validation_catches_typo_in_partial_target():
    broken_partial_config = {
        "workflows": [
            {"name": "mock_prep", "params": {"raw_uri": "s3://bucket/data"}},
            {
                "name": "mock_train",
                "params": {
                    "optimizer": {
                        "_target_": "torch.optim.SGD",
                        "_partial_": True,
                        "learning_rat_typo": 0.01,  # Misspelled parameter name!
                    },
                },
            },
        ]
    }
    with pytest.raises(
        PipelineValidationError, match=r"Unexpected arguments \['learning_rat_typo'\]"
    ):
        validate_pipeline_dag(broken_partial_config)


# def test_pipeline_orchestrator_nested_targets_and_partial_end_to_end():


def test_dynamic_plugin_file_with_unified_registry_end_to_end(tmp_path):
    plugin_file = tmp_path / "custom_research_plugin.py"
    plugin_code = textwrap.dedent("""
                                  from typing import TypedDict, Any
                                  from distrops.registry.registry import registry
                                  
                                  @registry.register(registry_name="loss", name="custom_focal_loss")
                                  class CustomFocalLoss:
                                      def __init__(self, focal_gamma: float, focal_alpha: float = 0.25):
                                          self.gamma = focal_gamma
                                          self.alpha = focal_alpha
                                          
                                      def compute(self, base_val: float) -> float:
                                          return base_val * self.gamma * self.alpha
                                          
                                          
                                  class PluginStageOutput(TypedDict):
                                      computed_loss: float
                                  
                                  
                                  @registry.register(registry_name="workflows", name="plugin_eval_workflow")
                                  class PluginEvalWorkflow:
                                      def __call__(self, loss: Any,) -> PluginStageOutput:
                                          #loss_cls = registry.get(registry_name="loss", name_or_path=loss)
                                          #loss_fn = loss_cls(focal_gamma=focal_gamma, focal_alpha=focal_alpha)
                                          return {"computed_loss": loss.compute(10.0)}
                                     
                                    
                                
                                  """)
    plugin_file.write_text(plugin_code)
    ray.init(
        ignore_reinit_error=True,
        num_cpus=2,
        runtime_env={"env_vars": {"PYTHONPATH": "src"}},
    )
    try:
        invalid_config = {
            "plugins": [str(plugin_file)],
            "workflows": [
                {
                    "name": "plugin_eval_workflow",
                    "resources": {"cpu": 1, "gpu": 0.0},
                    "params": {"loss": {"_target_": "custom_focal_loss"}},
                }
            ],
        }
        orchestrator_fail = PipelineOrchestrator(invalid_config)
        with pytest.raises(
            PipelineValidationError,
            match="Missing required arguments \\['focal_gamma'\\]",
        ):
            orchestrator_fail.run()

        valid_config = {
            "plugins": [str(plugin_file)],
            "workflows": [
                {
                    "name": "plugin_eval_workflow",
                    "resources": {"cpu": 1, "gpu": 0.0},
                    "params": {
                        "loss": {
                            "_target_": "custom_focal_loss",
                            "focal_gamma": 2.0,
                            "focal_alpha": 0.5,
                        },
                    },
                }
            ],
        }
        orchestrator_pass = PipelineOrchestrator(valid_config)
        result = orchestrator_pass.run()
        assert result == {"computed_loss": 10.0}
    finally:
        ray.shutdown()


@pytest.fixture
def mock_registry():
    return {"mock_prep": MockPrepWorkflow, "mock_train": MockTrainWorkflow}


def test_signature_get_expected_arguments():
    def target_fn(a: int, /, b: str, c: float = 1.5, *, d: bool = True):
        return (a, b, c, d)

    config = {
        "a": 10,
        "b": "hello",
        "d": False,
        "unused_infra_key": "/tmp/ray",
        "gpu": 0.0,
    }
    args, kwargs = get_expected_arguments(target_fn, config)
    assert args == (10,)
    assert kwargs == {"b": "hello", "c": 1.5, "d": False}
    assert target_fn(*args, **kwargs) == (10, "hello", 1.5, False)


def test_dag_validation_fails_on_missing_upstream_key():
    broken_config = {
        "workflows": [
            {
                "name": "mock_train",
                "params": {
                    "loss": {
                        "_target_": "torch.nn.CrossEntropyLoss",
                        "label_smoothing": 0.1,
                    },
                    "optimizer": {
                        "_target_": "torch.optim.SGD",
                        "_partial_": True,
                        "lr": 0.025,
                        "momentum": 0.9,
                    },
                },
            }
        ]
    }

    with pytest.raises(PipelineValidationError, match="Missing required argument"):
        validate_pipeline_dag(broken_config)


def test_dag_validation_fails_on_unregistered_workflow():
    unregistered_config = {
        "workflows": [
            {"name": "non_existent_step", "params": {}},
        ]
    }
    with pytest.raises(
        PipelineValidationError,
        match="non_existent_step not found in workflows registry",
    ):
        validate_pipeline_dag(unregistered_config)


def test_pipeline_orchestrator_nested_targets_and_partial_end_to_end_execution():
    ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        config = {
            "workflows": [
                {
                    "name": "mock_prep",
                    "resources": {"cpu": 1, "gpu": 0.0},
                    "params": {
                        "raw_uri": "dataset_v1",
                        "scale": 4,
                        "raw_features": 6,
                        "num_classes": 4,
                    },
                },
                {
                    "name": "mock_train",
                    "resources": {"cpu": 1, "gpu": 0.0},
                    "params": {
                        "loss": {
                            "_target_": "torch.nn.CrossEntropyLoss",
                            "label_smoothing": 0.1,
                        },
                        "optimizer": {
                            "_target_": "torch.optim.SGD",
                            "_partial_": True,
                            "lr": 0.025,
                            "momentum": 0.9,
                        },
                    },
                },
            ]
        }
        orchestrator = PipelineOrchestrator(config)
        result = orchestrator.run()

        assert result["optimizer_lr"] == 0.025
        assert isinstance(result["final_loss"], float)
        assert orchestrator.pipeline_state["input_dim"] == 6
    finally:
        ray.shutdown()


def test_resolve_search_spaces_and_dry_run_sampling():
    """
    Verifies that '_target_' + '_search_space_: true' resolves both Ray Tune primitives
    and custom registered distributions while leaving runtime '_target_' blocks untouched.
    """
    raw_config = {
        "workflows": [
            {
                "name": "mock_prep",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {
                    "raw_uri": "s3://bucket/data",
                    "raw_features": {
                        "_target_": "custom_scaled_choice",
                        "_search_space_": True,
                        "base_values": [4, 8],
                        "multiplier": 2,
                    },
                },
            },
            {
                "name": "mock_train",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {
                    "loss": {"_target_": "torch.nn.CrossEntropyLoss"},
                    "optimizer": {
                        "_target_": "torch.optim.SGD",
                        "_partial_": True,
                        "lr": {
                            "_target_": "ray.tune.loguniform",
                            "_search_space_": True,
                            "lower": 1e-3,
                            "upper": 1e-1,
                        },
                    },
                },
            },
        ]
    }

    assert validate_pipeline_dag(raw_config) is True
    resolved_space = resolve_search_spaces(raw_config)
    prep_sampler = resolved_space["workflows"][0]["params"]["raw_features"]
    lr_sampler = resolved_space["workflows"][1]["params"]["optimizer"]["lr"]

    assert isinstance(prep_sampler, tune.search.sample.Categorical)
    assert prep_sampler.categories == [8, 16]
    assert isinstance(lr_sampler, tune.search.sample.Float)

    # Runtime _target_ blocks must remain dicts until worker execution
    assert resolved_space["workflows"][1]["params"]["loss"] == {
        "_target_": "torch.nn.CrossEntropyLoss"
    }

    # Sample concrete values and re-verify DAG contracts
    sampled_cfg = _sample_resolved_search_spaces(resolved_space)
    assert sampled_cfg["workflows"][0]["params"]["raw_features"] in [8, 16]
    assert 1e-3 <= sampled_cfg["workflows"][1]["params"]["optimizer"]["lr"] <= 1e-1
    assert validate_pipeline_dag(sampled_cfg) is True


def test_runner_train_hyperparameter_search_end_to_end(tmp_path):
    """
    Writes a temporary YAML manifest using '_target_' + '_search_space_: true'
    with both ray.tune.loguniform and a custom plugin distribution, then executes
    train_hyperparameter_search(config_path) end-to-end.
    """
    plugin_file = tmp_path / "custom_dist_plugin.py"
    plugin_file.write_text(
        textwrap.dedent("""
                        from ray import tune
                        from distrops.registry.registry import registry
                        from typing import TypedDict, Callable
                        import functools
                        import torch
                        
                        @registry.register(registry_name="raw_features", name="plugin_feature_choice")
                        def plugin_feature_choice(options: list):
                            return tune.choice(options)
                            
                            
                        class PluginPrepOutput(TypedDict):
                            processed_uri: str
                            input_dim: int
                            num_classes: int

                        class PluginTrainOutput(TypedDict):
                            final_loss: float
                            optimizer_lr: float

                        @registry.register(registry_name="workflows", name="plugin_mock_prep")
                        class PluginMockPrep:
                            def __call__(self, raw_uri: str, raw_features: int = 8, num_classes: int = 3) -> PluginPrepOutput:
                                return {
                                    "processed_uri": f"{raw_uri}_ok",
                                    "input_dim": raw_features,
                                    "num_classes": num_classes,
                                }

                        @registry.register(registry_name="workflows", name="plugin_mock_train")
                        class PluginMockTrain:
                            def __call__(
                                self,
                                processed_uri: str,
                                input_dim: int,
                                num_classes: int,
                                loss: torch.nn.Module,
                                optimizer: Callable,
                            ) -> PluginTrainOutput:
                                model = torch.nn.Linear(input_dim, num_classes)
                                opt = optimizer(model.parameters())
                                x = torch.randn(4, input_dim)
                                y = torch.randint(0, num_classes, (4,))
                                opt.zero_grad()
                                loss_val = loss(model(x), y)
                                loss_val.backward()
                                opt.step()
                                return {
                                    "final_loss": float(loss_val.item()),
                                    "optimizer_lr": float(opt.param_groups[0]["lr"]),
                                }
                        """)
    )

    config_file = tmp_path / "hpo_unified_config.yml"
    yaml_payload = {
        "plugins": [str(plugin_file)],
        "infrastructure": {
            "storage_path": str(tmp_path / "runner_ray_results"),
            "experiment_name": "runner_unified_hpo_test",
            "trial_cpu": 1,
            "trial_gpu": 0.0,
        },
        "hpo_bounds": {
            "metric": "final_loss",
            "mode": "min",
            "num_samples": 2,
            "search_alg": {
                "_target_": "ray.tune.search.optuna.OptunaSearch",
                "metric": "final_loss",
                "mode": "min",
            },
            "scheduler": {
                "_target_": "ray.tune.schedulers.ASHAScheduler",
                "time_attr": "training_iteration",
                "max_t": 1,
                "grace_period": 1,
            },
        },
        "workflows": [
            {
                "name": "plugin_mock_prep",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {
                    "raw_uri": "s3://bucket/data",
                    "raw_features": {
                        "_target_": "plugin_feature_choice",
                        "_search_space_": True,
                        "options": [4, 8],
                    },
                },
            },
            {
                "name": "plugin_mock_train",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {
                    "loss": {"_target_": "torch.nn.CrossEntropyLoss"},
                    "optimizer": {
                        "_target_": "torch.optim.SGD",
                        "_partial_": True,
                        "lr": {
                            "_target_": "ray.tune.loguniform",
                            "_search_space_": True,
                            "lower": 0.01,
                            "upper": 0.05,
                        },
                    },
                },
            },
        ],
    }

    config_file.write_text(yaml.safe_dump(yaml_payload))

    try:
        results, best_result = train_hyperparameter_search(config_path=str(config_file))
        assert len(results) == 2
        assert "final_loss" in best_result.metrics
        assert 0.01 <= best_result.metrics["optimizer_lr"] <= 0.05
    finally:
        ray.shutdown()


def test_untyped_dict_fallback_and_stage_override(tmp_path):
    """Verifies Dict[str, Any] return hints relax strict downstream checks and stage params override upstream keys."""
    cfg = {
        "workflows": [
            {
                "name": "untyped_dict_prep",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {"seed_val": 5},
            },
            {
                "name": "downstream_consumer",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {"dynamic_key": 100},
            },
        ]
    }
    assert validate_pipeline_dag(cfg) is True
    ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        orch = PipelineOrchestrator(cfg)
        result = orch.run()
        assert result == {"consumed_val": 101}
        assert orch.pipeline_state["stage_0_untyped_dict_prep"] == {"dynamic_key": 10}
    finally:
        ray.shutdown()


def test_cli_train_subcommand_end_to_end(tmp_path, monkeypatch):
    """Tests `distrops train --config_path ...` CLI entrypoint end-to-end."""
    config_file = tmp_path / "cli_train.yml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "infrastructure": {"storage_path": str(tmp_path / "cli_out")},
                "workflows": [{"name": "untyped_dict_prep"}],
            }
        )
    )
    monkeypatch.setattr(
        "sys.argv", ["distrops", "train", "--config_path", str(config_file)]
    )
    try:
        main()
    finally:
        ray.shutdown()


def test_workflow_non_dict_return_raises_type_error():
    """Ensures workflows returning non-dict objects trigger a clear TypeError."""
    cfg = {
        "workflows": [
            {
                "name": "broken_return_workflow",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {},
            }
        ]
    }
    ray.init(ignore_reinit_error=True, num_cpus=1)
    try:
        orch = PipelineOrchestrator(cfg)
        with pytest.raises(TypeError, match="must return a dict"):
            orch.run()
    finally:
        ray.shutdown()


def test_workflow_custom_registry_override_end_to_end():
    """
    Verifies that a step registered under a non-default namespace (e.g., 'custom_tasks')
    can be resolved via '_registry_' in both validate_pipeline_dag and PipelineOrchestrator.
    """
    config = {
        "workflows": [
            {
                "name": "custom_namespace_step",
                "_registry_": "custom_tasks",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {"multiplier": 4},
            }
        ]
    }
    assert validate_pipeline_dag(config) is True

    ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        orchestrator = PipelineOrchestrator(config)
        result = orchestrator.run()
        assert result == {"custom_task_result": 40}
    finally:
        ray.shutdown()


def test_live_per_epoch_metrics_streaming():
    """Verifies PipelineOrchestrator drains metrics_queue live via ray.wait across multiple epochs."""
    cfg = {
        # "plugins": [__file__],
        "workflows": [
            {
                "name": "multi_epoch_streaming_task",
                # "_registry_": "tasks",
                "resources": {"cpu": 1, "gpu": 0.0},
                "params": {"epochs": 3},
            }
        ]
    }
    ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        orch = PipelineOrchestrator(cfg)
        q = RayQueue()
        streamed_reports = []

        final_out = orch.run(metrics_queue=q, report_fn=streamed_reports.append)
        assert len(streamed_reports) == 3
        assert streamed_reports[0]["eval_loss"] == pytest.approx(1.0)
        assert streamed_reports[-1]["eval_loss"] == pytest.approx(1.0 / 3)
        assert final_out["eval_accuracy"] == pytest.approx(0.7)
    finally:
        ray.shutdown()


def test_gradient_descent_task_with_parquet_and_isolated_checkpoints(tmp_path):
    """Tests GradientDescentTask end-to-end on real Parquet files with _partial_ optimizer and custom loss."""
    train_parquet = tmp_path / "train.parquet"
    test_parquet = tmp_path / "test.parquet"
    ckpt_dir = tmp_path / "checkpoints"

    train_df = pd.DataFrame(
        {"x": [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]] * 4, "y": [0, 1] * 4}
    )

    test_df = pd.DataFrame(
        {
            "x": [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]],
            "y": [0, 1],
        }
    )
    train_df.to_parquet(train_parquet)
    test_df.to_parquet(test_parquet)

    cfg = {
        "workflows": [
            {
                "name": "gradient_descent",
                "_registry_": "tasks",
                "resources": {"cpu": 1, "gpu": 0},
                "params": {
                    "train_data_path": str(train_parquet),
                    "test_data_path": str(test_parquet),
                    "checkpoint_dir": str(ckpt_dir),
                    "epochs": 2,
                    "batch_size": 4,
                    "model": {
                        "_target_": "torch.nn.Linear",
                        "in_features": 4,
                        "out_features": 2,
                    },
                    "loss": {"_target_": "torch.nn.CrossEntropyLoss"},
                    "optimizer": {
                        "_target_": "torch.optim.AdamW",
                        "_partial_": True,
                        "lr": 0.01,
                    },
                },
            }
        ]
    }

    assert validate_pipeline_dag(cfg) is True
    ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        orch = PipelineOrchestrator(cfg)
        q = RayQueue()
        reports = []
        result = orch.run(metrics_queue=q, report_fn=reports.append)

        assert len(reports) == 2
        assert "eval_loss" in result and "eval_accuracy" in result
        assert result["checkpoint_point"].endswith("best_model.pt")
        assert (tmp_path / result["checkpoint_point"]).exists()
        assert os.path.dirname(result["checkpoint_point"]) != str(ckpt_dir)
        assert os.path.exists(result["checkpoint_point"])
    finally:
        ray.shutdown()


def test_detached_dataset_prep_coordinator_deduplication(tmp_path, monkeypatch):
    """Verifies _DatasetPrepCoordinator builds Parquet files once and hits cache on concurrent calls."""
    out_dir = str(tmp_path / "shared_prep")
    ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        os.makedirs(out_dir, exist_ok=True)
        train_p = os.path.join(out_dir, "train.parquet")
        test_p = os.path.join(out_dir, "test.parquet")
        pd.DataFrame({"input_ids": [[1, 2]], "labels": [0]}).to_parquet(train_p)
        pd.DataFrame({"input_ids": [[1, 2]], "labels": [0]}).to_parquet(test_p)

        actor = _DatasetPrepCoordinator.options(
            name="test_prep_coord_singleton",
            namespace="distrops_test",
            lifetime="detached",
            get_if_exists=True,
        ).remote()

        res1, res2 = ray.get(
            [
                actor.ensure_prepared.remote("unused_ds", "unused_tok", out_dir, 16),
                actor.ensure_prepared.remote("unused_ds", "unused_tok", out_dir, 16),
            ]
        )
        assert res1 == res2 == {"train_data_path": train_p, "test_data_path": test_p}
    finally:
        ray.shutdown()


def test_cli_hpo_subcommand_end_to_end(tmp_path, monkeypatch):
    """Tests `distrops hpo --config_path ...` CLI subcommand end-to-end with multi-epoch streaming."""

    plugin_file = tmp_path / "streaming_plugin.py"
    plugin_file.write_text(
        textwrap.dedent("""
            from distrops.registry.registry import registry

            @registry.register(registry_name="tasks", name="cli_streaming_task")
            class CliStreamingTask:
                def __call__(self, epochs: int = 2, metrics_queue=None) -> dict:
                    for ep in range(epochs):
                        if metrics_queue is not None:
                            metrics_queue.put({"eval_loss": 1.0 / (ep + 1)})
                    return {"eval_loss": 1.0 / epochs}
        """)
    )

    config_file = tmp_path / "cli_hpo.yml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "plugins": [str(plugin_file)],
                "infrastructure": {
                    "storage_path": str(tmp_path / "cli_hpo_out"),
                    "experiment_name": "cli_hpo_smoke",
                    "trial_cpu": 1,
                    "trial_gpu": 0.0,
                },
                "hpo_bounds": {
                    "metric": "eval_loss",
                    "mode": "min",
                    "num_samples": 2,
                    "scheduler": {
                        "_target_": "ray.tune.schedulers.ASHAScheduler",
                        "time_attr": "training_iteration",
                        "max_t": 2,
                        "grace_period": 1,
                    },
                },
                "workflows": [
                    {
                        "name": "cli_streaming_task",
                        "_registry_": "tasks",
                        "resources": {"cpu": 1, "gpu": 0.0},
                        "params": {
                            "epochs": {
                                "_target_": "ray.tune.choice",
                                "_search_space_": True,
                                "categories": [1, 2],
                            }
                        },
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(
        "sys.argv", ["distrops", "hpo", "--config_path", str(config_file)]
    )
    try:
        main()
    finally:
        ray.shutdown()


def test_best_trial_only_checkpoint_callback_prunes_suboptimal_trials(tmp_path):
    """
    Verifies that BestTrialOnlyCheckpointCallback deletes suboptimal/pruned trial
    checkpoints immediately while keeping only the single global best checkpoint on disk.
    """
    plugin_file = tmp_path / "ckpt_prune_plugin.py"
    plugin_file.write_text(
        textwrap.dedent(
            """
            import os
            import uuid
            from distrops.registry.registry import registry
            
            @registry.register(registry_name="tasks", name="dummy_ckpt_task")
            class DummyCkptTask:
                def __call__(self, loss_val: float, staging_dir: str, metrics_queue=None) -> dict:
                    run_dir = os.path.join(staging_dir, f"run_{uuid.uuid4().hex[:8]}")
                    os.makedirs(run_dir, exist_ok=True)
                    ckpt_file = os.path.join(run_dir, "best_model.pt")
                    with open(ckpt_file, "w") as f:
                        f.write(f"weights_for_loss_{loss_val}")
                        
                    payload = {"eval_loss": loss_val, "checkpoint_point": ckpt_file}
                    if metrics_queue is not None:
                        metrics_queue.put(payload)
                    return payload
            """
        )
    )

    staging_dir = tmp_path / "staging"
    storage_dir = tmp_path / "ray_ckpt_results"
    config_file = tmp_path / "ckpt_prune_config.yml"

    config_file.write_text(
        yaml.safe_dump(
            {
                "plugins": [str(plugin_file)],
                "infrastructure": {
                    "storage_path": str(storage_dir),
                    "experiment_name": "ckpt_prune_test",
                    "trial_cpu": 1,
                    "trial_gpu": 0.0,
                },
                "hpo_bounds": {
                    "metric": "eval_loss",
                    "mode": "min",
                    "num_samples": 3,
                },
                "workflows": [
                    {
                        "name": "dummy_ckpt_task",
                        "_registry_": "tasks",
                        "resources": {"cpu": 1, "gpu": 0.0},
                        "params": {
                            "staging_dir": str(staging_dir),
                            "loss_val": {
                                "_target_": "ray.tune.grid_search",
                                "_search_space_": True,
                                "values": [0.9, 0.2, 0.6],
                            },
                        },
                    }
                ],
            }
        )
    )
    try:
        results, best_result = train_hyperparameter_search(config_path=str(config_file))
        assert len(results) == 9
        assert best_result.metrics["eval_loss"] == pytest.approx(0.2)

        assert best_result.checkpoint is not None
        assert os.path.exists(best_result.checkpoint.path)
        assert os.path.exists(
            os.path.join(best_result.checkpoint.path, "best_model.pt")
        )

        surviving_ckpts = [
            r.checkpoint.path
            for r in results
            if r.checkpoint is not None and os.path.exists(r.checkpoint.path)
        ]
        assert len(surviving_ckpts) == 1
        assert surviving_ckpts[0] == best_result.checkpoint.path
    finally:
        ray.shutdown()


def test_keep_all_trials_best_checkpoints_when_pruning_disabled(tmp_path):
    """
    Verifies that setting `keep_best_trial_only: False` in hpo_bounds preserves
    each trial's individual best checkpoint for post-sweep evaluation.
    """
    plugin_file = tmp_path / "ckpt_keep_all_plugin.py"
    plugin_file.write_text(
        textwrap.dedent(
            """
            import os
            import uuid
            from distrops.registry.registry import registry

            @registry.register(registry_name="tasks", name="dummy_keep_all_task")
            class DummyKeepAllTask:
                def __call__(self, loss_val: float, staging_dir: str, metrics_queue=None) -> dict:
                    run_dir = os.path.join(staging_dir, f"run_{uuid.uuid4().hex[:8]}")
                    os.makedirs(run_dir, exist_ok=True)
                    ckpt_file = os.path.join(run_dir, "best_model.pt")
                    with open(ckpt_file, "w") as f:
                        f.write(f"weights_for_loss_{loss_val}")

                    payload = {"eval_loss": loss_val, "checkpoint_point": ckpt_file}
                    if metrics_queue is not None:
                        metrics_queue.put(payload)
                    return payload
            """
        )
    )
    config_file = tmp_path / "ckpt_keep_all_config.yml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "plugins": [str(plugin_file)],
                "infrastructure": {
                    "storage_path": str(tmp_path / "ray_keep_all_results"),
                    "experiment_name": "ckpt_keep_all_test",
                    "trial_cpu": 1,
                    "trial_gpu": 0.0,
                },
                "hpo_bounds": {
                    "metric": "eval_loss",
                    "mode": "min",
                    "num_samples": 1,
                    "keep_best_trial_only": False,
                },
                "workflows": [
                    {
                        "name": "dummy_keep_all_task",
                        "_registry_": "tasks",
                        "resources": {"cpu": 1, "gpu": 0.0},
                        "params": {
                            "staging_dir": str(tmp_path / "staging"),
                            "loss_val": {
                                "_target_": "ray.tune.grid_search",
                                "_search_space_": True,
                                "values": [0.9, 0.2, 0.6],
                            },
                        },
                    }
                ],
            }
        )
    )
    try:
        results, best_result = train_hyperparameter_search(config_path=str(config_file))
        assert len(results) == 3
        surviving_ckpts = [
            r.checkpoint.path
            for r in results
            if r.checkpoint is not None and os.path.exists(r.checkpoint.path)
        ]
        assert len(surviving_ckpts) == 3
    finally:
        ray.shutdown()


def test_single_train_rejects_search_space_config(tmp_path):
    """
    Verifies that `distrops train` (run_single_train) fails fast with
    PipelineValidationError when given a config containing `_search_space_: true`.
    """
    config_file = tmp_path / "invalid_train_with_hpo_space.yml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "workflows": [
                    {
                        "name": "gradient_descent",
                        "_registry_": "tasks",
                        "resources": {"cpu": 1, "gpu": 0.0},
                        "params": {
                            "train_data_path": "train.parquet",
                            "test_data_path": "test.parquet",
                            "model": {
                                "_target_": "torch.nn.Linear",
                                "in_features": 4,
                                "out_features": 2,
                            },
                            "optimizer": {
                                "_target_": "torch.optim.AdamW",
                                "_partial_": True,
                                "lr": {
                                    "_target_": "torch.optim.AdamW",
                                    "_search_space_": True,
                                    "lower": 1.0e-5,
                                    "upper": 5.0e-4,
                                },
                            },
                        },
                    }
                ]
            }
        )
    )

    with pytest.raises(
        PipelineValidationError, match="workflows\\.0\\.params\\.optimizer\\.lr"
    ):
        run_single_train(config_path=str(config_file))


def test_gradient_descent_task_scheduler_num_training_steps_injection(tmp_path):
    """
    Verifies GradientDescentTask dynamically injects `max_steps` as `num_training_steps`
    only when omitted from the partial scheduler, and preserves explicit user values.
    """
    train_parquet = tmp_path / "train.parquet"
    test_parquet = tmp_path / "test.parquet"

    # 8 samples with batch_size=4 and epochs=3 => expected max_steps = (8 // 4) * 3 = 6
    df = pd.DataFrame(
        {
            "x": [[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]] * 4,
            "y": [0, 1] * 4,
        }
    )
    df.to_parquet(train_parquet)
    df.head(2).to_parquet(test_parquet)

    received_steps = []

    def spy_warmup_scheduler(optimizer, num_warmup_steps: int, num_training_steps: int):
        received_steps.append((num_warmup_steps, num_training_steps))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    task = GradientDescentTask()

    # Case 1: `num_training_steps` omitted -> dynamically computed max_steps (6) is injected
    omitted_scheduler = functools.partial(spy_warmup_scheduler, num_warmup_steps=1)
    task(
        train_data_path=str(train_parquet),
        test_data_path=str(test_parquet),
        model=torch.nn.Linear(4, 2),
        optimizer=functools.partial(torch.optim.AdamW, lr=0.01),
        loss=torch.nn.CrossEntropyLoss(),
        scheduler=omitted_scheduler,
        checkpoint_dir=str(tmp_path / "ckpt_auto"),
        epochs=3,
        batch_size=4,
    )
    assert received_steps[-1] == (1, 6)

    # Case 2: `num_training_steps=99` explicitly bound -> user value (99) is preserved
    explicit_scheduler = functools.partial(
        spy_warmup_scheduler, num_warmup_steps=2, num_training_steps=99
    )
    task(
        train_data_path=str(train_parquet),
        test_data_path=str(test_parquet),
        model=torch.nn.Linear(4, 2),
        optimizer=functools.partial(torch.optim.AdamW, lr=0.01),
        loss=torch.nn.CrossEntropyLoss(),
        scheduler=explicit_scheduler,
        checkpoint_dir=str(tmp_path / "ckpt_explicit"),
        epochs=3,
        batch_size=4,
    )
    assert received_steps[-1] == (2, 99)


def test_optional_typeddict_key_does_not_satisfy_required_downstream_param():
    class BaseStageOutput(TypedDict):
        train_data_path: str

    class Stage0Output(BaseStageOutput, total=False):
        optional_meta: str

    @registry.register(name="test_opt_producer", registry_name="tasks")
    class ProducerTask:
        def __call__(self) -> Stage0Output:
            return {"train_data_path": "/tmp/train.parquet"}

    @registry.register(name="test_opt_consumer", registry_name="tasks")
    class ConsumerTask:
        def __call__(self, train_data_path: str, optional_meta: str) -> dict:
            return {}

    config = {
        "workflows": [
            {"name": "test_opt_producer", "_registry_": "tasks", "params": {}},
            {"name": "test_opt_consumer", "_registry_": "tasks", "params": {}},
        ]
    }

    with pytest.raises(PipelineValidationError, match="optional_meta"):
        validate_pipeline_dag(config)
