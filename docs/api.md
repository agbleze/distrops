# API Reference

This section provides a complete api reference for distrops


---

## Core Orchestration (`distrops.engine`)
::: distrops.engine
    options:
      members:
        - PipelineOrchestrator
        - HuggingFaceDataWorkflow
        - DataPrepOutput

---

## HPO & Training Runner (`distrops.runner`)
::: distrops.runner
    options:
      members:
        - train_single_pipeline
        - train_hyperparameter_search
        - BestTrialOnlyCheckpointCallback
        - main

---

## Built-In Compute Tasks (`distrops.task`)
::: distrops.task
    options:
      members:
        - GradientDescentTask
        - GradientDescentOutput

---

## Unified Registry (`distrops.registry`)
::: distrops.registry
    options:
      members:
        - Registry
        - registry

---

## Dry-Run DAG Validator (`distrops.validator`)
::: distrops.validator
    options:
      members:
        - validate_pipeline_dag
        - PipelineValidationError

---

## Target & Partial Resolution (`distrops.utils`)
::: distrops.utils
    options:
      members:
        - resolve_config_targets
        - get_expected_arguments

---

## Dynamic Plugin Loader (`distrops.plugin`)
::: distrops.plugin
    options:
      members:
        - load_plugins
