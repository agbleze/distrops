import logging
import math

from ray import tune

logger = logging.getLogger(__name__)


class BestTrialOnlyCheckpointCallback(tune.Callback):
    """
    Deletes checkpoints of pruned or suboptimal trials immediately upon completion
    across both local and remote filesystems (S3/GCS/local) so disk usage stays
    bounded to active trials + 1 global best.
    """

    def __init__(self, metric: str, mode: str = "min"):
        self.metric = metric
        self.mode = mode
        self.best_trial_id: str | None = None
        self.best_score = float("inf") if mode == "min" else float("-inf")

    def _is_better_or_earlier_tie(self, score: float, trial_id: str) -> bool:
        if not math.isfinite(score):
            return False
        if score == self.best_score:
            return self.best_trial_id is None or trial_id < self.best_trial_id
        return (
            score < self.best_score if self.mode == "min" else score > self.best_score
        )

    @staticmethod
    def _delete_checkpoint(trial) -> None:
        ckpt = trial.checkpoint
        if ckpt is None or not ckpt.path:
            return
        try:
            ckpt.filesystem.delete_dir(ckpt.path)
        except (OSError, FileNotFoundError) as exc:
            logger.warning(
                "Failed to delete suboptimal checkpoint at %s: %s", ckpt.path, exc
            )

    def on_trial_complete(self, iteration, trials, trial, **info):
        score = trial.last_result.get(self.metric)
        if score is not None and self._is_better_or_earlier_tie(score, trial.trial_id):
            for prev_trial in trials:
                if (
                    prev_trial.trial_id == self.best_trial_id
                    and prev_trial.trial_id != trial.trial_id
                ):
                    self._delete_checkpoint(prev_trial)
            self.best_score = score
            self.best_trial_id = trial.trial_id
        elif trial.trial_id != self.best_trial_id:
            self._delete_checkpoint(trial)
