import shutil
import tempfile
import time

from ray.util.queue import Queue as RayQueue
from tensorboardX import SummaryWriter

from distrops.orchestrator.engine import PipelineOrchestrator
from distrops.utils.config_utils import assert_no_search_spaces
from distrops.utils.uri_utils import (
    is_remote_uri,
    join_uri,
    normalize_uri,
    sync_dir_to_remote,
)
from distrops.utils.utils import init_ray_cluster, load_config_file


def run_single_train(config_path: str):
    config = load_config_file(config_path=config_path)
    assert_no_search_spaces(config)
    infra_config = config.get("infrastructure", {})
    storage_path = normalize_uri(infra_config.get("storage_path", "./ray_results"))
    exp_name = infra_config.get("experiment_name", "distrops_experiment")
    run_dir = join_uri(storage_path, exp_name, f"train_run_{int(time.time())}")

    remote = is_remote_uri(run_dir)
    local_log_dir = tempfile.mkdtemp(prefix="distrops_tb_") if remote else run_dir
    writer = SummaryWriter(logdir=local_log_dir)
    metrics_queue = RayQueue()

    def _log_train_metrics(metrics: dict) -> None:
        step = metrics.get("training_iteration", 0)
        for key, val in metrics.items():
            if isinstance(val, (int, float)) and key != "training_iteration":
                writer.add_scalar(f"ray/tune/{key}", val, global_step=step)
        writer.flush()
        if remote:
            sync_dir_to_remote(local_dir=local_log_dir, remote_dir_uri=run_dir)

    init_ray_cluster(infra_config)
    orchestrator = PipelineOrchestrator(config)
    try:
        final_metrics = orchestrator.run(
            metrics_queue=metrics_queue, report_fn=_log_train_metrics
        )
    finally:
        writer.close()
        if remote:
            sync_dir_to_remote(local_dir=local_log_dir, remote_dir_uri=run_dir)
            shutil.rmtree(local_log_dir, ignore_errors=True)

    print(f"Pipeline execution complete. Final metrics: {final_metrics}")
    return final_metrics
