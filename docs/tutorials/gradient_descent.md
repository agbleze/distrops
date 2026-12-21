# Gradient Descent Training (`gradient_descent`)

**Registry Name:** `gradient_descent` (`_registry_: "tasks"`)  
**Class:** `distrops.task.gradient_descent_task.GradientDescentTask`

`GradientDescentTask` task executes single-node or distributed PyTorch training and validation loops for **classification** across text (NLP transformers), vision (CNNs/ViTs), audio, and dense tabular feature tensors—handling device placement, dynamic learning rate scheduler binding, per-epoch validation telemetry, and best-checkpoint persistence automatically.

---

## Input Parameters (`params`)

| Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `train_data_path` | `str` | Yes | — | Absolute local path or cloud URI (`s3://...`, `gs://...`) to the training Parquet file or directory. Automatically injected from upstream `DataPrepOutput` when omitted in YAML. |
| `test_data_path` | `str` | Yes | — | Absolute local path or cloud URI to the validation/test Parquet file or directory. Automatically injected from upstream `DataPrepOutput` when omitted in YAML. |
| `model` | `torch.nn.Module` | Yes | — | Instantiated PyTorch module (declared via `_target_`). Automatically moved to `cuda` when `torch.cuda.is_available()` is `True`, otherwise `cpu`. |
| `optimizer` | `Callable` | Yes | — | `_partial_: true` optimizer factory (e.g., `torch.optim.AdamW`) invoked at runtime as `optimizer(model.parameters())`. |
| `loss` | `torch.nn.Module \| None` | No | `None` | Criterion module accepting `(logits, targets)`. Required for tensor-input models (`inputs`/`x`); optional for Hugging Face models that return `.loss` when `labels` are passed. |
| `scheduler` | `Callable \| None` | No | `None` | `_partial_: true` learning rate scheduler factory invoked as `scheduler(opt)` and stepped once per training mini-batch (`lr_scheduler.step()`). |
| `checkpoint_dir` | `str` | No | `"./checkpoints"` | Target directory or cloud URI for saving `best_model.pt`. When omitted in YAML, `PipelineOrchestrator` defaults it to `<storage_path>/<experiment_name>/checkpoints` (or `.staging_checkpoints` during `distrops hpo`). |
| `epochs` | `int` | No | `3` | Total number of passes over `train_data_path`. |
| `batch_size` | `int` | No | `16` | Mini-batch size passed to `ray.data.Dataset.iter_torch_batches`. |
| `drop_last` | `bool` | No | `False` | Whether to drop the trailing incomplete mini-batch in each training epoch. |
| `local_shuffle_buffer_size` | `int` | No | `1000` | Row buffer size used by Ray Data for streaming local batch shuffling during training. |

---

## Output Contract (`GradientDescentOutput`)

Upon completing all epochs, `GradientDescentTask` returns a `GradientDescentOutput` `TypedDict` into `pipeline_state`:

| Key | Type | Description |
| :--- | :--- | :--- |
| `checkpoint_point` | `str` | Normalized local path or cloud URI (`<checkpoint_dir>/_<run_id>/best_model.pt`) of the weights from the epoch with the lowest `eval_loss`. |
| `eval_loss` | `float` | Lowest mean validation loss achieved across all epochs. |
| `eval_accuracy` | `float` | Validation classification accuracy (`argmax(logits, dim=-1) == targets`) recorded at the epoch with the lowest `eval_loss`. |

---

## Supported Modalities & Parquet Schema Contracts

`GradientDescentTask` routes batches automatically based on the columns present in `train_data_path` and `test_data_path`:

| Modality | Required Parquet Columns | Tensor Shape & Dtype | Forward & Loss Invocation |
| :--- | :--- | :--- | :--- |
| **NLP / Sequence Transformers** | `input_ids`, `attention_mask` (optional), `labels` (or `y`) | `int64` token IDs `(B, L)` and class indices `(B,)` | Calls `model(**batch)`. Uses `outputs.loss` if `loss` is `None`; otherwise calls `loss(logits, targets)`. |
| **Vision (CNN / ViT)** | `inputs` (or `x`), `labels` (or `y`) | Pre-processed image tensors `(B, C, H, W)` (auto-cast to `float32`) and class indices `(B,)` | Calls `model(inputs)` and evaluates `loss(logits, targets)`. |
| **Tabular / Dense Embeddings** | `inputs` (or `x`), `labels` (or `y`) | Feature vectors `(B, D)` (auto-cast to `float32`) and class indices `(B,)` | Calls `model(inputs)` and evaluates `loss(logits, targets)`. |

### Operational Boundaries & Explicit Constraints

* **Single-Label Classification Only:** Validation computes `preds = torch.argmax(logits, dim=-1)` and `preds == targets`, requiring model outputs of shape `(B, num_classes)` and 1D integer class targets `(B,)`. Continuous regression, semantic segmentation, and object detection require a dedicated task plugin.
* **No In-Loop Data Augmentation:** `ray.data.read_parquet` streams pre-materialized tensors directly into the model. Stochastic transforms (such as random image crops or flips) must be applied during an upstream preprocessing stage before writing Parquet splits.
* **Loss Resolution Requirement:** If your model does not return an object with a non-null `.loss` attribute (standard PyTorch `nn.Module` models return raw logit tensors), you **must** declare a `loss:` `_target_` (such as `torch.nn.CrossEntropyLoss`), or `GradientDescentTask` raises a `ValueError`.

---

## Runtime Execution Mechanics

### 1. Dynamic Step Calculation & Scheduler Binding
When `scheduler` is configured as a `_partial_: true` factory, `GradientDescentTask` inspects its signature before instantiation:
* Computes `steps_per_epoch = total_samples // batch_size` (if `drop_last=True`) or `math.ceil(total_samples / batch_size)` (if `drop_last=False`), and `max_steps = steps_per_epoch * epochs`.
* If the scheduler requires `num_training_steps` (e.g., `transformers.get_linear_schedule_with_warmup`) or `total_steps` (e.g., `torch.optim.lr_scheduler.OneCycleLR`) **and** that argument was not bound in YAML, `GradientDescentTask` injects `max_steps` automatically. Explicit values declared in YAML are preserved untouched.
* `lr_scheduler.step()` is called **once per training batch** immediately after `opt.step()`.

### 2. Per-Epoch Validation, Telemetry & Checkpointing
At the end of every epoch (`1..epochs`), `GradientDescentTask`:
1. Switches `model.eval()` and computes sample-weighted mean validation loss (`avg_eval_loss`) and accuracy (`eval_accuracy`) across `test_data_path` under `torch.no_grad()`.
2. If `avg_eval_loss < best_eval_loss`, serializes `model.state_dict()` to `<checkpoint_dir>/_<run_id>/best_model.pt` via `save_torch_state_dict` (supporting both local filesystems and `s3://`/`gs://` URIs).
3. Emits `{"training_iteration", "eval_loss", "eval_accuracy", "checkpoint_point"}` to `metrics_queue` for live TensorBoard logging and `ASHAScheduler` early-stopping evaluation.

---

## Complete YAML Examples

=== "NLP Transformer (Hugging Face)"

    ```yaml
    workflows:
      - name: "gradient_descent"
        _registry_: "tasks"
        resources: { cpu: 2, gpu: 0.5 }
        params:
          epochs: 3
          batch_size: 16
          model:
            _target_: "transformers.AutoModelForSequenceClassification.from_pretrained"
            pretrained_model_name_or_path: "microsoft/deberta-v3-small"
            num_labels: 77
          optimizer:
            _target_: "torch.optim.AdamW"
            _partial_: true
            lr: 3.0e-5
          scheduler:
            _target_: "transformers.get_linear_schedule_with_warmup"
            _partial_: true
            num_warmup_steps: 20
    ```

=== "Vision / Tensor Classification (PyTorch)"

    ```yaml
    workflows:
      - name: "gradient_descent"
        _registry_: "tasks"
        resources: { cpu: 4, gpu: 0.5 }
        params:
          train_data_path: "/mnt/shared/vision_data/train.parquet"
          test_data_path: "/mnt/shared/vision_data/test.parquet"
          epochs: 10
          batch_size: 32
          model:
            _target_: "torchvision.models.resnet18"
            num_classes: 10
          optimizer:
            _target_: "torch.optim.AdamW"
            _partial_: true
            lr: 1.0e-3
            weight_decay: 1.0e-4
          loss:
            _target_: "torch.nn.CrossEntropyLoss"
    ```