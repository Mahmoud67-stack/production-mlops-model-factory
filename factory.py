"""Train, register, approve, deploy, and roll back binary classifiers."""

import argparse
import hashlib
import json
import math
import random
import sqlite3
from contextlib import closing
from statistics import mean, pstdev

from datasets_uci import DATASETS, load


def probability(model, values):
    if len(values) != len(model["features"]) or not all(map(math.isfinite, values)):
        raise ValueError("expected one finite numeric value per feature")
    z = model["bias"] + sum(
        w * (x - mu) / scale
        for w, x, mu, scale in zip(
            model["weights"], values, model["means"], model["scales"], strict=True
        )
    )
    return 1 / (1 + math.exp(-max(-40, min(40, z))))


def train(features, data, provenance, seed=42):
    if (
        not features
        or len(features) != len(set(features))
        or any(
            len(x) != len(features) or y not in (0, 1) or not all(map(math.isfinite, x))
            for x, y in data
        )
    ):
        raise ValueError("invalid feature schema or training data")
    rng = random.Random(seed)  # noqa: S311 - reproducible dataset split
    train_rows, test_rows = [], []
    for label in (0, 1):
        group = [row for row in data if row[1] == label]
        if len(group) < 5:
            raise ValueError("need at least five rows per class")
        rng.shuffle(group)
        cutoff = max(1, len(group) // 5)
        test_rows.extend(group[:cutoff])
        train_rows.extend(group[cutoff:])

    columns = list(zip(*(x for x, _ in train_rows), strict=True))
    means = [mean(col) for col in columns]
    scales = [pstdev(col) or 1.0 for col in columns]
    weights = [0.0] * len(features)
    positives = sum(y for _, y in train_rows)
    bias = math.log(positives / (len(train_rows) - positives))
    model = {
        "features": features,
        "means": means,
        "scales": scales,
        "bias": bias,
        "weights": weights,
        "seed": seed,
        "provenance": provenance,
    }
    vectors = [
        ([(v - m) / s for v, m, s in zip(x, means, scales, strict=True)], y) for x, y in train_rows
    ]
    for _ in range(120):
        grad = [0.0] * len(weights)
        intercept = 0.0
        for x, y in vectors:
            z = model["bias"] + sum(a * b for a, b in zip(weights, x, strict=True))
            error = 1 / (1 + math.exp(-max(-40, min(40, z)))) - y
            intercept += error
            for i, value in enumerate(x):
                grad[i] += error * value
        model["bias"] -= 0.12 * intercept / len(vectors)
        for i, item in enumerate(grad):
            weights[i] -= 0.12 * (item / len(vectors) + 0.01 * weights[i])

    predictions = [(probability(model, x), y) for x, y in test_rows]
    # ROC AUC via sorted scores with average ranks for ties.
    sorted_rows = sorted(predictions)
    rank_sum = 0.0
    start = 0
    while start < len(sorted_rows):
        end = start + 1
        while end < len(sorted_rows) and sorted_rows[end][0] == sorted_rows[start][0]:
            end += 1
        rank_sum += (start + 1 + end) / 2 * sum(y for _, y in sorted_rows[start:end])
        start = end
    pos = sum(y for _, y in predictions)
    neg = len(predictions) - pos
    model["metrics"] = {
        "roc_auc": (rank_sum - pos * (pos + 1) / 2) / (pos * neg),
        "brier": mean((p - y) ** 2 for p, y in predictions),
        "test_count": len(predictions),
    }
    return model


class Registry:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS models (
                  use_case TEXT, version TEXT, artifact TEXT, approved INTEGER DEFAULT 0,
                  PRIMARY KEY (use_case, version)
                );
                CREATE TABLE IF NOT EXISTS deployments (
                  sequence INTEGER PRIMARY KEY, use_case TEXT NOT NULL, version TEXT NOT NULL
                );
            """)

    def register(self, use_case, model):
        artifact = json.dumps(model, sort_keys=True, allow_nan=False)
        version = hashlib.sha256(artifact.encode()).hexdigest()[:16]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO models VALUES (?, ?, ?, 0)", (use_case, version, artifact)
            )
        return version

    def active(self, use_case):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                """
                SELECT m.version, m.artifact FROM deployments d JOIN models m
                USING (use_case, version) WHERE d.use_case=? ORDER BY sequence DESC LIMIT 1
            """,
                (use_case,),
            ).fetchone()
        if row is None:
            raise ValueError("no deployed model")
        return row[0], json.loads(row[1])

    def transition(self, operation, use_case, version=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if operation == "rollback":
                history = db.execute(
                    """
                    SELECT version FROM deployments WHERE use_case=?
                    ORDER BY sequence DESC LIMIT 1
                """,
                    (use_case,),
                ).fetchone()
                if not history:
                    raise ValueError("no deployment history")
                prior = db.execute(
                    """
                    SELECT version FROM deployments WHERE use_case=? AND version<>?
                    ORDER BY sequence DESC LIMIT 1
                """,
                    (use_case, history[0]),
                ).fetchone()
                if not prior:
                    raise ValueError("no prior distinct deployment")
                version = prior[0]
            row = db.execute(
                "SELECT artifact, approved FROM models WHERE use_case=? AND version=?",
                (use_case, version),
            ).fetchone()
            if row is None:
                raise ValueError("version not registered")
            if operation == "approve":
                if json.loads(row[0])["metrics"]["roc_auc"] < 0.65:
                    raise ValueError("holdout ROC AUC below 0.65")
                db.execute(
                    "UPDATE models SET approved=1 WHERE use_case=? AND version=?",
                    (use_case, version),
                )
            elif operation in {"deploy", "rollback"}:
                if not row[1]:
                    raise ValueError("version has not been approved")
                db.execute(
                    "INSERT INTO deployments (use_case, version) VALUES (?, ?)", (use_case, version)
                )
            else:
                raise ValueError("unsupported lifecycle operation")
        return version


def drift(model, rows):
    if not rows or any(
        len(row) != len(model["features"]) or not all(map(math.isfinite, row)) for row in rows
    ):
        raise ValueError("expected finite feature rows")
    signals = []
    for feature, column, average, scale in zip(
        model["features"], zip(*rows, strict=True), model["means"], model["scales"], strict=True
    ):
        shift = abs(mean(column) - average) / scale
        signals.append({"feature": feature, "standardized_mean_shift": shift, "flagged": shift > 1})
    return signals


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("operation", choices=["train", "approve", "deploy", "rollback"])
    parser.add_argument("use_case", choices=DATASETS)
    parser.add_argument("--version")
    parser.add_argument("--mlflow-uri", help="Optional local MLflow tracking URI for training")
    args = parser.parse_args()
    registry = Registry(args.db)
    if args.operation == "train":
        model = train(*load(args.use_case))
        version = registry.register(args.use_case, model)
        if args.mlflow_uri:
            import mlflow

            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment("portfolio-" + args.use_case)
            with mlflow.start_run():
                mlflow.log_params({"version": version, "seed": model["seed"]})
                mlflow.log_metrics(model["metrics"])
                mlflow.log_dict(model, "model.json")
        print(json.dumps({"version": version, **model["metrics"]}))
    else:
        print(registry.transition(args.operation, args.use_case, args.version))


if __name__ == "__main__":
    cli()
