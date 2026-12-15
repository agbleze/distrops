# Hugging Face LLM Data Preprocessing (`prepare_huggingface_data`)
!!!abstract
    **Task Name:** `prepare_huggingface_data`

    **Registry Name:** `tasks`

    **Class:** `distrops.task.hugging_face_llm_data_preprocess.HuggingFaceDataWorkflow`

`prepare_huggingface_data` task (translates to `HuggingFaceDataWorkflow` internal class object) ingests datasets from the Hugging Face Hub, tokenizes batches of text splits, and writes atomic Apache Parquet artifacts (`train.parquet` and `test.parquet`) ready for streaming into downstream training tasks. It is meant to be used at the data access and preprocessing stage.

---

## Input Parameters (`params`)

| Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `dataset_name` | `str` | Yes | — | Hugging Face Hub dataset identifier (e.g., `"legacy-datasets/banking77"`, `"imdb"`) or local dataset path. |
| `pretrained_model_name_or_path` | `str` | Yes | — | Hugging Face tokenizer identifier or local model directory passed to `AutoTokenizer.from_pretrained`. |
| `output_dir` | `str` | Yes | — | Target local directory or cloud URI (`s3://...`, `gs://...`) where `train.parquet` and `test.parquet` are written. |
| `max_length` | `int` | No | `128` | Maximum sequence length for truncation and padding (`padding="max_length"`, `truncation=True`). |
| `max_samples` | `int | None` | No | `None` | Optional maximum data points to use per split; `None` or `max_samples` value greater than full data processes the full dataset. Use a small `max_samples` value for fast smoke tests |

---

## Output Contract (`DataPrepOutput`)

Upon completion, `HuggingFaceDataWorkflow` emits a `DataPrepOutput` `TypedDict` into `pipeline_state`, automatically satisfying downstream stages (such as `gradient_descent` task) that accept `train_data_path` and `test_data_path`.

| Key | Type | Description |
| :--- | :--- | :--- |
| `train_data_path` | `str` | Normalized path or cloud URI to the tokenized training split (`<output_dir>/train.parquet`). |
| `test_data_path` | `str` | Normalized path or cloud URI to the tokenized evaluation split (`<output_dir>/test.parquet`). |

---

## Idempotent Caching & Concurrency Guarantees

Because `distrops hpo` evaluates multiple hyperparameter configurations against the same dataset simultaneously (if parameters of data task is not subject to tuning), `HuggingFaceDataWorkflow` enforces cluster-wide idempotency:

* **Deterministic Cache Key:** Cache identity is derived from `(normalize_uri(output_dir), max_samples)`. Equivalent paths (such as `s3://bucket/data//out/` and `s3://bucket/data/out`) map to the exact same cache key.
* **Single-Writer Synchronization:** Concurrent trials targeting the same `(output_dir, max_samples)` synchronize via a named detached coordinator. The first trial downloads, tokenizes, and commits the Parquet files; concurrent trials block without claiming GPUs and reuse the cached artifacts immediately.
* **Atomic Commits:** Tokenized splits are written to unique temporary files (`*.<uuid>.tmp`) and promoted to `train.parquet` and `test.parquet` via filesystem-agnostic `move_uri` operations, preventing partial or corrupted reads if a worker is interrupted.

!!!note 
    `prepare_huggingface_data` task fully supports persisting to both local and cloud storage

---

## Declaring `prepare_huggingface_data` task in configuration for use

`prepare_huggingface_data` task can be use as upstream task preceeding an LLM training, hyperparamter optimization or related workflows that matches it data and preprocessing. An example configuration is below



=== "`prepare_huggingface_data` task Specification"
    ```yaml
    workflows:
      - name: "prepare_huggingface_data"
        _registry_: "tasks"
        resources: { cpu: 4, gpu: 0.0 }
        params:
          dataset_name: "legacy-datasets/banking77"
          pretrained_model_name_or_path: "microsoft/deberta-v3-small"
          output_dir: "/mnt/shared/processed_banking77"
          max_length: 128
          max_samples: 1000
    ```

!!!info
    Note how the resources for the task and registry to access it from are marked right at the task level with `resources` and `_registry_` while all parameters that are needed to build the python object accessed for the task from the registry are passed to `params` block.

    With this, we are able to adapt the exact resource to use as well as parameters to run without getting into cluster code and task logic internals


