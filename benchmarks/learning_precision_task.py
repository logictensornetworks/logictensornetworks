"""Fixed ranking data and a stochastic-pivot LTN objective for precision comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from benchmarks.learning_precision_ops import linear


def _rng(seed: int, *stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *stream]))


def _balanced_pairs(
    features: np.ndarray, teacher: np.ndarray, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    scores = features @ teacher
    _, frequencies = np.unique(scores, return_counts=True)
    available = (len(features) ** 2 - int(np.square(frequencies).sum())) // 2
    if count < 2 or count % 2 or count // 2 > available:
        raise ValueError("Pair counts must be positive, even, and fit distinct non-tied pairs.")
    unordered: set[tuple[int, int]] = set()
    positives = []
    while len(positives) < count // 2:
        candidates = rng.integers(len(features), size=(max(32, count - 2 * len(positives)), 2))
        for left, right in candidates:
            key = min(left, right), max(left, right)
            if key in unordered or scores[left] == scores[right]:
                continue
            unordered.add(key)
            positives.append((left, right) if scores[right] > scores[left] else (right, left))
            if len(positives) == count // 2:
                break
    pairs = np.asarray(positives + [(right, left) for left, right in positives], dtype=np.int64)
    labels = np.concatenate((np.ones(count // 2), np.zeros(count // 2))).astype(np.float32)
    order = rng.permutation(count)
    return pairs[order], labels[order]


def make_data(
    seed: int = 1729,
    train_size: int = 4096,
    validation_size: int = 512,
    test_size: int = 1024,
    d: int = 8,
    label_count: int = 4096,
    validation_count: int = 16384,
    test_count: int = 32768,
) -> dict[str, np.ndarray]:
    """Make disjoint entity pools with balanced, unique pairs labeled by a fixed linear score.

    All arrays depend only on this data seed. Pair indices are local to their split; explicit
    entity IDs are globally disjoint. Each sampled non-tied unordered pair contributes one
    positive direction and one negative direction, with no self-pairs.
    """
    if d < 1 or min(train_size, validation_size, test_size) < 2:
        raise ValueError("Feature size must be positive and every entity pool needs two members.")
    teacher = _rng(seed, 1).normal(size=d).astype(np.float32)
    teacher /= np.linalg.norm(teacher)
    data = {"teacher": teacher}
    offset = 0
    splits = (
        ("train", train_size, label_count),
        ("validation", validation_size, validation_count),
        ("test", test_size, test_count),
    )
    for index, (name, size, count) in enumerate(splits):
        features = _rng(seed, 10 + index).normal(size=(size, d)).astype(np.float32)
        pairs, labels = _balanced_pairs(features, teacher, count, _rng(seed, 20 + index))
        data[name] = features
        data[f"{name}_pair_indices"] = pairs
        data[f"{name}_labels"] = labels
        data[f"{name}_entity_ids"] = np.arange(offset, offset + size, dtype=np.int64)
        offset += size
    return data


def pair_features(
    features: np.ndarray | torch.Tensor, pairs: np.ndarray | torch.Tensor
) -> torch.Tensor:
    """Concatenate feature vectors for explicitly selected ordered pairs."""
    features = torch.as_tensor(features, dtype=torch.float32)
    pairs = torch.as_tensor(pairs, dtype=torch.long, device=features.device)
    return torch.cat((features[pairs[:, 0]], features[pairs[:, 1]]), dim=1)


def cartesian_features(domain: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Materialize ordered pairs once, with x as the outer index and y as the inner index."""
    domain = torch.as_tensor(domain, dtype=torch.float32)
    n, d = domain.shape
    return torch.cat(
        (domain[:, None, :].expand(n, n, d), domain[None, :, :].expand(n, n, d)), dim=2
    ).reshape(n * n, 2 * d)


class Relation(torch.nn.Module):
    """A float32 linear relation with identical seeded initialization in both precision modes."""

    def __init__(
        self, seed: int, accurate: bool = False, chunk_rows: int = 65536, d: int = 8
    ) -> None:
        super().__init__()
        if d < 1 or chunk_rows < 1:
            raise ValueError("Feature size and backward chunk size must be positive.")
        weight = _rng(seed, 100).normal(scale=0.05, size=(2 * d, 1)).astype(np.float32)
        self.weight = torch.nn.Parameter(torch.from_numpy(weight))
        self.bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.accurate = accurate
        self.chunk_rows = chunk_rows

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return relation probabilities for concatenated pair features."""
        return torch.sigmoid(
            linear(features, self.weight, self.bias, self.accurate, self.chunk_rows)
        )


def build_batch(
    data: dict[str, np.ndarray],
    seed: int,
    step: int,
    domain_size: int,
    supervised_batch: int = 256,
    cartesian_features: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Select training-only domains, pivot and balanced labels with independent seeded streams.

    A complete training domain stays in canonical order, allowing its Cartesian feature matrix
    to be passed again on every step. Smaller domains are sampled without replacement and sorted.
    Cached features are accepted only for the complete canonical training domain.
    """
    train = data["train"]
    labels = data["train_labels"]
    if not 1 <= domain_size <= len(train):
        raise ValueError("Domain size must fit the training entity pool.")
    if cartesian_features is not None and domain_size != len(train):
        raise ValueError("Cached Cartesian features require the complete canonical domain.")
    if not 2 <= supervised_batch <= len(labels) or supervised_batch % 2:
        raise ValueError("A supervised batch must have an even size within the labeled pool.")
    domain_indices = (
        np.arange(len(train), dtype=np.int64)
        if domain_size == len(train)
        else np.sort(_rng(seed, step, 0).choice(len(train), domain_size, replace=False))
    )
    pivot_index = int(_rng(seed, step, 1).integers(len(train)))
    label_rng = _rng(seed, step, 2)
    selected = np.concatenate(
        [
            label_rng.choice(np.flatnonzero(labels == truth), supervised_batch // 2, replace=False)
            for truth in (0, 1)
        ]
    )
    supervised_indices = label_rng.permutation(selected)
    if cartesian_features is not None and cartesian_features.shape != (
        domain_size**2,
        2 * train.shape[1],
    ):
        raise ValueError("Cached Cartesian features must match the selected domain shape.")
    return {
        "domain_indices": domain_indices,
        "pivot_index": pivot_index,
        "supervised_indices": supervised_indices,
        "domain": torch.from_numpy(train[domain_indices]),
        "pivot": torch.from_numpy(train[[pivot_index]]),
        "supervised_features": pair_features(train, data["train_pair_indices"][supervised_indices]),
        "labels": torch.from_numpy(labels[supervised_indices]),
        "cartesian_features": cartesian_features,
    }


def objective(model: Relation, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Combine labeled truth and the pivot transitivity rule using stable LTN operators."""
    from ltn import fuzzy_ops

    aggregate = fuzzy_ops.Aggreg_pMeanError(p=2, stable=True)
    conjunction = fuzzy_ops.And_Prod(stable=True)
    implication = fuzzy_ops.Implies_Reichenbach(stable=True)
    domain, pivot = batch["domain"], batch["pivot"]
    n = len(domain)
    pairs = batch["cartesian_features"]
    if pairs is None:
        pairs = cartesian_features(domain)
    rxy = model(pairs).reshape(n, n)
    rxz = model(torch.cat((domain, pivot.expand(n, -1)), dim=1)).reshape(n, 1)
    rzy = model(torch.cat((pivot.expand(n, -1), domain), dim=1)).reshape(1, n)
    rule_sat = aggregate(implication(conjunction(rxz, rzy), rxy), axis=(0, 1))
    predictions = model(batch["supervised_features"]).reshape(-1)
    label_truth = torch.where(batch["labels"].bool(), predictions, 1.0 - predictions)
    label_sat = aggregate(label_truth, axis=0)
    sat = aggregate(torch.stack((label_sat, rule_sat)), axis=0)
    return {"loss": 1.0 - sat, "sat": sat, "label_sat": label_sat, "rule_sat": rule_sat}
