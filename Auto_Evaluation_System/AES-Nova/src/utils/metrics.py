"""Evaluation metrics implemented from scratch (no sklearn)."""
import math
from typing import List


def qwk(y_true: List[float], y_pred: List[float], min_rating=None, max_rating=None) -> float:
    """Quadratic Weighted Kappa."""
    y_true = [int(round(v)) for v in y_true]
    y_pred = [int(round(v)) for v in y_pred]
    if min_rating is None:
        min_rating = min(y_true + y_pred)
    if max_rating is None:
        max_rating = max(y_true + y_pred)
    num_ratings = int(max_rating - min_rating + 1)
    if num_ratings <= 1:
        return 1.0

    conf_mat = [[0] * num_ratings for _ in range(num_ratings)]
    for t, p in zip(y_true, y_pred):
        conf_mat[t - min_rating][p - min_rating] += 1

    num_scored = len(y_true)
    hist_true = [0] * num_ratings
    hist_pred = [0] * num_ratings
    for t in y_true:
        hist_true[t - min_rating] += 1
    for p in y_pred:
        hist_pred[p - min_rating] += 1

    numerator = 0.0
    denominator = 0.0
    for i in range(num_ratings):
        for j in range(num_ratings):
            expected_count = (hist_true[i] * hist_pred[j]) / num_scored
            d = ((i - j) ** 2) / ((num_ratings - 1) ** 2)
            numerator += d * conf_mat[i][j]
            denominator += d * expected_count

    if denominator == 0:
        return 1.0
    return 1.0 - (numerator / denominator)


def pearson_r(y_true: List[float], y_pred: List[float]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    mean_t = sum(y_true) / n
    mean_p = sum(y_pred) / n
    cov = sum((t - mean_t) * (p - mean_p) for t, p in zip(y_true, y_pred))
    var_t = sum((t - mean_t) ** 2 for t in y_true)
    var_p = sum((p - mean_p) ** 2 for p in y_pred)
    denom = math.sqrt(var_t * var_p)
    if denom == 0:
        return 0.0
    return cov / denom


def rmse(y_true: List[float], y_pred: List[float]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    return math.sqrt(sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / n)


def mae(y_true: List[float], y_pred: List[float]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / n


def spearman_r(y_true: List[float], y_pred: List[float]) -> float:
    def rank(values):
        indexed = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and values[indexed[j + 1]] == values[indexed[i]]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                ranks[indexed[k]] = avg_rank
            i = j + 1
        return ranks

    rt = rank(y_true)
    rp = rank(y_pred)
    return pearson_r(rt, rp)
