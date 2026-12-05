import os
import shutil

from ray import tune


class BestTrialOnlyCheckpointCallback(tune.Callback):
    """
    Deletes checkpoints of pruned or suboptimal trials immediately upon completion
    so disk usage stays bounded to at most 1 checkpoint per active trial + 1 global best.
    """
    def __init__(self, metric: str, mode: str = "min"):
        self.metric = metric
        self.mode = mode
        self.best_trial_id = None
        self.best_score = float("inf") if mode == "min" else float("-inf")
        
    def _is_better_or_earlier_tie(self, score: float, trial_id: str) -> bool:
        if score == self.best_score:
            return self.best_trial_id is None or trial_id < self.best_trial_id
        return score < self.best_score if self.mode == "min" else score > self.best_score
    
    def on_trial_complete(self, iteration, trials, trial, **info):
        score = trial.last_result.get(self.metric)
        if score is not None and self._is_better_or_earlier_tie(score, trial.trial_id):
            for prev_trial in trials:
                if (prev_trial.trial_id == self.best_trial_id 
                    and prev_trial.trial_id != trial.trial_id
                    and prev_trial.checkpoint
                    ):
                    
                    shutil.rmtree(prev_trial.checkpoint.path, ignore_errors=True)
            self.best_score = score
            self.best_trial_id = trial.trial_id
        elif trial.trial_id != self.best_trial_id:
            if trial.checkpoint and os.path.exists(trial.checkpoint.path):
                shutil.rmtree(trial.checkpoint.path, ignore_errors=True)