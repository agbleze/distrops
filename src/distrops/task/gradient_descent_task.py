import inspect
import math
import os
import uuid
from collections.abc import Callable
from typing import Any, TypedDict

import ray
import ray.data
import torch
from torch import nn

from distrops.registry.registry import registry
from distrops.utils.uri_utils import join_uri, save_torch_state_dict


class GradientDescentOutput(TypedDict):
    checkpoint_point: str
    eval_loss: float
    eval_accuracy: float


@registry.register(name="gradient_descent", registry_name="tasks")
class GradientDescentTask:
    def __call__(
        self,
        train_data_path: str,
        test_data_path: str,
        model: nn.Module,
        optimizer: Callable,
        loss: nn.Module | None = None,
        scheduler: Callable | None = None,
        checkpoint_dir: str = "./checkpoints",
        epochs: int = 3,
        batch_size: int = 16,
        drop_last: bool = False,
        local_shuffle_buffer_size=1000,
        metrics_queue: Any | None = None,
        *args,
        **kwargs,
    ) -> GradientDescentOutput:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print(f"metrics_queue: {metrics_queue}")
        opt = optimizer(model.parameters())
        # lr_scheduler = scheduler(opt) if scheduler is not None else None

        train_ds = ray.data.read_parquet(train_data_path)
        test_ds = ray.data.read_parquet(test_data_path)

        total_samples = train_ds.count()
        steps_per_epoch = (
            total_samples // batch_size
            if drop_last
            else math.ceil(total_samples / batch_size)
        )
        max_steps = steps_per_epoch * epochs

        if scheduler is not None:
            sched_params = inspect.signature(scheduler).parameters
            bound_kwargs = getattr(scheduler, "keywords", {})
            sched_kwargs = {}

            for key in ("num_training_steps", "total_steps"):
                param = sched_params.get(key)
                if (
                    param is not None
                    and param.default is inspect.Parameter.empty
                    and key not in bound_kwargs
                ):
                    sched_kwargs[key] = max_steps
                    break

            lr_scheduler = scheduler(opt, **sched_kwargs)
        else:
            lr_scheduler = None

        run_id = uuid.uuid4().hex[:8]
        run_checkpoint_dir = join_uri(checkpoint_dir, f"_{run_id}")
        #os.makedirs(run_checkpoint_dir, exist_ok=True)
        best_eval_loss = float("inf")
        best_eval_acc = 0.0
        best_checkpoint = ""

        for epoch in range(epochs):
            model.train()
            train_stream = train_ds.iter_torch_batches(
                batch_size=batch_size,
                drop_last=drop_last,
                local_shuffle_buffer_size=local_shuffle_buffer_size,
            )

            for batch in train_stream:
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                opt.zero_grad()

                if "input_ids" in batch:
                    outputs = model(**batch)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                else:
                    inputs = batch.get("inputs") or batch.get("x")
                    if isinstance(inputs, torch.Tensor) and inputs.is_floating_point():
                        inputs = inputs.float()
                    outputs = model(inputs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs

                if loss is not None:
                    targets = (
                        batch.get("labels") if "labels" in batch else batch.get("y")
                    )
                    step_loss = loss(logits, targets)
                elif hasattr(outputs, "loss") and outputs.loss is not None:
                    step_loss = outputs.loss
                else:
                    raise ValueError(
                        "Model did not return '.loss' and no custom 'loss' _target_ was provided."
                    )

                step_loss.backward()
                opt.step()
                if lr_scheduler is not None:
                    lr_scheduler.step()

            model.eval()
            val_loss_sum = 0.0
            correct = 0
            total_eval = 0

            test_stream = test_ds.iter_torch_batches(batch_size=batch_size)
            with torch.no_grad():
                for batch in test_stream:
                    batch = {
                        k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }
                    targets = (
                        batch.get("labels") if "labels" in batch else batch.get("y")
                    )

                    if "input_ids" in batch:
                        outputs = model(**batch)
                        logits = (
                            outputs.logits if hasattr(outputs, "logits") else outputs
                        )
                    else:
                        inputs = batch.get("inputs") or batch.get("x")
                        if (
                            isinstance(inputs, torch.Tensor)
                            and inputs.is_floating_point()
                        ):
                            inputs = inputs.float()
                        outputs = model(inputs)
                        logits = (
                            outputs.logits if hasattr(outputs, "logits") else outputs
                        )

                    if loss is not None:
                        batch_loss = loss(logits, targets)
                    else:
                        batch_loss = outputs.loss

                    batch_n = targets.size(0)
                    val_loss_sum += float(batch_loss.item()) * batch_n
                    preds = torch.argmax(logits, dim=-1)
                    correct += int((preds == targets).sum().item())
                    total_eval += batch_n

            avg_eval_loss = val_loss_sum / max(total_eval, 1)
            eval_accuracy = correct / max(total_eval, 1)
            print(
                f"Epoch {epoch + 1}/{epochs} | Eval Loss: {avg_eval_loss:.4f} | Eval Acc: {eval_accuracy:.4f}",
                flush=True,
            )

            saved_ckpt_path = None
            if avg_eval_loss < best_eval_loss:
                best_eval_loss = avg_eval_loss
                best_eval_acc = eval_accuracy
                target_ckpt = join_uri(run_checkpoint_dir, "best_model.pt")
                best_checkpoint = save_torch_state_dict(model.state_dict(), target_ckpt)
                saved_ckpt_path = best_checkpoint

            if metrics_queue is not None:
                metric_payload = {
                    "training_iteration": epoch + 1,
                    "eval_loss": avg_eval_loss,
                    "eval_accuracy": eval_accuracy,
                }

                if saved_ckpt_path is not None:
                    metric_payload["checkpoint_point"] = saved_ckpt_path
                metrics_queue.put(metric_payload)

        return {
            "checkpoint_point": best_checkpoint,
            "eval_loss": best_eval_loss,
            "eval_accuracy": best_eval_acc,
        }
