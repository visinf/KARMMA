import json
import os
from typing import Any, Dict, Optional

import torch


def _topk_correct(logits: torch.Tensor, labels: torch.Tensor, k: int) -> int:
    """Count samples whose label is inside the top-k predictions.

    Parameters
    ----------
    logits : torch.Tensor
        Logits with shape (B, num_classes).
    labels : torch.Tensor
        Ground-truth labels with shape (B,).
    k : int
        Number of predictions to consider.

    Returns
    -------
    int
        Number of correct top-k predictions.
    """
    k = min(k, logits.shape[-1])
    topk = logits.topk(k=k, dim=-1).indices
    return torch.sum((topk == labels.unsqueeze(1)).any(dim=1)).item()


def _accuracy(correct: float, total: int) -> float:
    """Convert correct predictions into a percentage.

    Parameters
    ----------
    correct : float
        Number of correct predictions.
    total : int
        Number of processed samples.

    Returns
    -------
    float
        Accuracy in percent.
    """
    return 100.0 * correct / total if total else 0.0


def save_metrics(metrics: Dict[str, Any], results_file: str) -> None:
    """Save evaluation metrics to a JSON file.

    Parameters
    ----------
    metrics : Dict[str, Any]
        Evaluation metrics to save.
    results_file : str
        Output JSON file.
    """
    results_dir = os.path.dirname(results_file)
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(metrics, f, indent=2)


def print_and_save_metrics(evaluator: Any, results_file: Optional[str] = None) -> None:
    """Print evaluation metrics and optionally save them to disk.

    Parameters
    ----------
    evaluator : Any
        Evaluator containing accumulated predictions.
    results_file : str, optional
        Output JSON file. Metrics are only saved when this value is provided.
    """
    evaluator.evaluate()
    metrics = {
        metric_name: float(metric_value)
        for metric_name, metric_value in evaluator.metrics.items()
    }

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.2f}")

    if results_file is not None:
        save_metrics(metrics, results_file)


class EvaluatorSomething:
    """Evaluator for Something-Something action classification."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset accumulated metrics."""
        self.action_top1 = 0.0
        self.action_top5 = 0.0
        self.metrics = {}
        self.processed_instances = 0

    def process(self, model_output: Dict[str, torch.Tensor], labels: Dict[str, torch.Tensor]) -> None:
        """Accumulate metrics for one batch.

        Parameters
        ----------
        model_output : Dict[str, torch.Tensor]
            Model logits keyed by action head.
        labels : Dict[str, torch.Tensor]
            Ground-truth labels keyed by action head.
        """
        logits = model_output["action"]

        batch_size = logits.shape[0]
        logits = logits.mean(dim=1)
        action_labels = labels["action"]

        self.action_top1 += torch.sum(logits.argmax(dim=-1) == action_labels).item()
        self.action_top5 += _topk_correct(logits, action_labels, k=5)
        self.processed_instances += batch_size

    def evaluate(self) -> Dict[str, float]:
        """Compute scalar metrics.

        Returns
        -------
        Dict[str, float]
            Main metrics used by Lightning logging.
        """
        action_top1_acc = _accuracy(self.action_top1, self.processed_instances)
        action_top5_acc = _accuracy(self.action_top5, self.processed_instances)

        self.metrics = {
            "action_top1_acc": action_top1_acc,
            "action_top5_acc": action_top5_acc,
        }
        return {"action_acc": action_top1_acc}

    def evaluate_verbose(self) -> Dict[str, str]:
        """Compute verbose metrics with confidence estimates.

        Returns
        -------
        Dict[str, str]
            Verbose metrics ready to print.
        """
        self.evaluate()
        for metric_name, metric_value in self.metrics.items():
            self.metrics[metric_name] = f"{metric_value:.2f}"
        return self.metrics


class EvaluatorEpic:
    """Evaluator for EPIC-KITCHENS noun, verb, and action accuracy."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset accumulated metrics."""
        self.noun_top1 = 0.0
        self.noun_top5 = 0.0
        self.verb_top1 = 0.0
        self.verb_top5 = 0.0
        self.action_top1 = 0.0
        self.metrics = {}
        self.processed_instances = 0

    def process(self, model_output: Dict[str, torch.Tensor], labels: Dict[str, torch.Tensor]) -> None:
        """Accumulate metrics for one batch.

        Parameters
        ----------
        model_output : Dict[str, torch.Tensor]
            Model logits keyed by action head.
        labels : Dict[str, torch.Tensor]
            Ground-truth labels keyed by action head.
        """
        logits_noun = model_output["noun"]
        logits_verb = model_output["verb"]

        batch_size = logits_noun.shape[0]
        logits_noun = logits_noun.mean(dim=1)
        logits_verb = logits_verb.mean(dim=1)

        labels_noun = labels["noun"]
        labels_verb = labels["verb"]

        noun_correct = logits_noun.argmax(dim=-1) == labels_noun
        verb_correct = logits_verb.argmax(dim=-1) == labels_verb

        self.noun_top1 += torch.sum(noun_correct).item()
        self.noun_top5 += _topk_correct(logits_noun, labels_noun, k=5)
        self.verb_top1 += torch.sum(verb_correct).item()
        self.verb_top5 += _topk_correct(logits_verb, labels_verb, k=5)
        self.action_top1 += torch.sum(noun_correct & verb_correct).item()
        self.processed_instances += batch_size

    def evaluate(self) -> Dict[str, float]:
        """Compute scalar metrics.

        Returns
        -------
        Dict[str, float]
            Main metrics used by Lightning logging.
        """
        noun_top1_acc = _accuracy(self.noun_top1, self.processed_instances)
        noun_top5_acc = _accuracy(self.noun_top5, self.processed_instances)
        verb_top1_acc = _accuracy(self.verb_top1, self.processed_instances)
        verb_top5_acc = _accuracy(self.verb_top5, self.processed_instances)
        action_acc = _accuracy(self.action_top1, self.processed_instances)

        self.metrics = {
            "noun_top1_acc": noun_top1_acc,
            "noun_top5_acc": noun_top5_acc,
            "verb_top1_acc": verb_top1_acc,
            "verb_top5_acc": verb_top5_acc,
            "action_acc": action_acc,
        }
        return {
            "noun_acc": noun_top1_acc,
            "verb_acc": verb_top1_acc,
            "action_acc": action_acc,
        }

    def evaluate_verbose(self) -> Dict[str, str]:
        """Compute verbose metrics with confidence estimates.

        Returns
        -------
        Dict[str, str]
            Verbose metrics ready to print.
        """
        self.evaluate()
        for metric_name, metric_value in self.metrics.items():
            self.metrics[metric_name] = f"{metric_value:.2f}"
        return self.metrics


get_evaluator = {
    "SSv2": EvaluatorSomething,
    "EK100": EvaluatorEpic,
}
