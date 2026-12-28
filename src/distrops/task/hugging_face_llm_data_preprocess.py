import hashlib
import logging
import os
import uuid

import ray
from datasets import load_dataset
from ray.exceptions import RayActorError
from transformers import AutoTokenizer

from distrops.core.output_type import DataPrepOutput
from distrops.registry.registry import registry
from distrops.utils.uri_utils import (
    cleanup_stale_tmp_files,
    is_remote_uri,
    join_uri,
    move_uri,
    normalize_uri,
    uri_exists,
)

logger = logging.getLogger(__name__)


@ray.remote
class _DatasetPrepCoordinator:
    """Cluster-wide singleton actor that serializes dataset prep across all nodes."""

    def ensure_prepared(
        self,
        dataset_name: str,
        pretrained_model_name_or_path: str,
        output_dir: str,
        max_length: int,
        max_samples: int | None = None,
    ) -> DataPrepOutput:
        normalized_output_dir = normalize_uri(output_dir)
        if not is_remote_uri(normalized_output_dir):
            os.makedirs(output_dir, exist_ok=True)

        train_path = join_uri(output_dir, "train.parquet")
        test_path = join_uri(output_dir, "test.parquet")

        if uri_exists(train_path) and uri_exists(test_path):
            print(
                f"ALREADY EXIST - HuggingFaceDataWorkflow: train_path: {train_path} and test_path: {test_path}"
            )
            return {"train_data_path": train_path, "test_data_path": test_path}

        cleanup_stale_tmp_files(normalized_output_dir)

        raw_ds = load_dataset(dataset_name)
        if max_samples is not None:
            for split in raw_ds:
                limit = min(max_samples, len(raw_ds[split]))
                raw_ds[split] = raw_ds[split].select(range(limit))

        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, use_fast=False
        )

        def tokenize_batch(batch):
            tokens = tokenizer(
                batch["text"],
                max_length=max_length,
                truncation=True,
                padding="max_length",
            )
            if "label" in batch:
                tokens["labels"] = batch["label"]
            elif "labels" in batch:
                tokens["labels"] = batch["labels"]
            return tokens

        tmp_id = uuid.uuid4().hex[:8]
        tmp_train = f"{train_path}.{tmp_id}.tmp"
        tmp_test = f"{test_path}.{tmp_id}.tmp"

        train_cols_to_remove = raw_ds["train"].column_names
        test_cols_to_remove = raw_ds["test"].column_names

        raw_ds["train"].map(
            tokenize_batch, batched=True, remove_columns=train_cols_to_remove
        ).to_parquet(tmp_train)

        raw_ds["test"].map(
            tokenize_batch, batched=True, remove_columns=test_cols_to_remove
        ).to_parquet(tmp_test)

        move_uri(tmp_train, train_path)
        move_uri(tmp_test, test_path)

        return {"train_data_path": train_path, "test_data_path": test_path}


@registry.register(name="prepare_huggingface_data", registry_name="workflows")
class HuggingFaceDataWorkflow:
    def __call__(
        self,
        dataset_name,
        pretrained_model_name_or_path,
        output_dir,
        max_length: int | None = 128,
        max_samples: int | None = None,
    ) -> DataPrepOutput:
        normalized_output_dir = normalize_uri(output_dir)
        cache_key = f"{normalized_output_dir}_{max_samples}"
        dir_hash = hashlib.md5(cache_key.encode("utf-8")).hexdigest()[:12]
        actor_name = f"prep_coordinator_{dir_hash}"

        for attempt in range(2):
            coordinator = _DatasetPrepCoordinator.options(
                name=actor_name,
                namespace="distrops",
                lifetime="detached",
                get_if_exists=True,
            ).remote()
            try:
                return ray.get(
                    coordinator.ensure_prepared.remote(
                        dataset_name=dataset_name,
                        pretrained_model_name_or_path=pretrained_model_name_or_path,
                        output_dir=normalized_output_dir,
                        max_length=max_length,
                        max_samples=max_samples,
                    )
                )
            except RayActorError:
                if attempt == 1:
                    raise
                try:
                    ray.kill(coordinator, no_restart=True)
                except (RayActorError, ValueError) as kill_err:
                    logger.debug(
                        f"Stale coordinator {actor_name} already terminated: {kill_err}"
                    )
