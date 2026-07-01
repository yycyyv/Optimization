import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    optimizer: str
    scheduler: str
    lr: float
    weight_decay: float = 0.0
    epochs: int = 20
    batch_size: int = 128
    seed: int = 42
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


class MLP:
    def __init__(self, input_dim, hidden1, hidden2, output_dim, rng):
        self.params = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / input_dim), (input_dim, hidden1)),
            "b1": np.zeros(hidden1),
            "W2": rng.normal(0.0, math.sqrt(2.0 / hidden1), (hidden1, hidden2)),
            "b2": np.zeros(hidden2),
            "W3": rng.normal(0.0, math.sqrt(2.0 / hidden2), (hidden2, output_dim)),
            "b3": np.zeros(output_dim),
        }
        self.cache = {}

    def forward(self, x):
        z1 = x @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(z2, 0.0)
        logits = a2 @ self.params["W3"] + self.params["b3"]
        self.cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2}
        return logits

    def backward(self, grad_logits):
        x = self.cache["x"]
        z1 = self.cache["z1"]
        a1 = self.cache["a1"]
        z2 = self.cache["z2"]
        a2 = self.cache["a2"]

        grads = {}
        grads["W3"] = a2.T @ grad_logits
        grads["b3"] = grad_logits.sum(axis=0)

        da2 = grad_logits @ self.params["W3"].T
        dz2 = da2 * (z2 > 0.0)
        grads["W2"] = a1.T @ dz2
        grads["b2"] = dz2.sum(axis=0)

        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (z1 > 0.0)
        grads["W1"] = x.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads


def softmax_cross_entropy(logits, labels):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    n = labels.shape[0]
    loss = -np.log(probs[np.arange(n), labels] + 1e-12).mean()
    grad = probs
    grad[np.arange(n), labels] -= 1.0
    grad /= n
    return loss, grad


def accuracy(logits, labels):
    return float((logits.argmax(axis=1) == labels).mean())


class SGD:
    def step(self, params, grads, lr, weight_decay=0.0):
        for key in params:
            grad = grads[key]
            if weight_decay and key.startswith("W"):
                grad = grad + weight_decay * params[key]
            params[key] -= lr * grad


class Adam:
    def __init__(self, params, beta1=0.9, beta2=0.999, eps=1e-8):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}

    def step(self, params, grads, lr, weight_decay=0.0):
        self.t += 1
        for key in params:
            grad = grads[key]
            if weight_decay and key.startswith("W"):
                grad = grad + weight_decay * params[key]
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[key] / (1.0 - self.beta1**self.t)
            v_hat = self.v[key] / (1.0 - self.beta2**self.t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    def step(self, params, grads, lr, weight_decay=0.0):
        self.t += 1
        for key in params:
            grad = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[key] / (1.0 - self.beta1**self.t)
            v_hat = self.v[key] / (1.0 - self.beta2**self.t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
            if weight_decay and key.startswith("W"):
                params[key] -= lr * weight_decay * params[key]


def current_lr(base_lr, scheduler, step, total_steps):
    if scheduler == "fixed":
        return base_lr
    if scheduler == "cosine":
        min_lr = base_lr * 0.01
        progress = min(step, total_steps) / max(total_steps, 1)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown scheduler: {scheduler}")


def make_optimizer(config, params):
    if config.optimizer == "sgd":
        return SGD()
    if config.optimizer == "adam":
        return Adam(params, config.beta1, config.beta2, config.eps)
    if config.optimizer == "adamw":
        return AdamW(params, config.beta1, config.beta2, config.eps)
    raise ValueError(f"Unknown optimizer: {config.optimizer}")


def load_mnist(test_size=10000, quick=False, synthetic=False, seed=42, data_dir=Path("scikit_learn_data")):
    if synthetic:
        n_samples = 2500 if quick else 10000
        x, y = make_classification(
            n_samples=n_samples,
            n_features=784,
            n_informative=80,
            n_redundant=20,
            n_classes=10,
            random_state=seed,
        )
        x = x.astype(np.float32)
        x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
        return train_test_split(x, y.astype(np.int64), test_size=0.2, random_state=seed, stratify=y)

    data_dir.mkdir(parents=True, exist_ok=True)
    data = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", data_home=data_dir)
    x = data.data.astype(np.float32) / 255.0
    y = data.target.astype(np.int64)
    if quick:
        x, _, y, _ = train_test_split(
            x,
            y,
            train_size=3000,
            random_state=seed,
            stratify=y,
        )
        test_size = 500
    return train_test_split(x, y, test_size=test_size, random_state=seed, stratify=y)


def iterate_batches(x, y, batch_size, rng):
    indices = rng.permutation(len(x))
    for start in range(0, len(x), batch_size):
        batch_idx = indices[start : start + batch_size]
        yield x[batch_idx], y[batch_idx]


def evaluate(model, x, y, batch_size):
    losses = []
    correct = 0
    total = 0
    for start in range(0, len(x), batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        logits = model.forward(xb)
        loss, _ = softmax_cross_entropy(logits, yb)
        losses.append(loss * len(xb))
        correct += int((logits.argmax(axis=1) == yb).sum())
        total += len(xb)
    return float(sum(losses) / total), float(correct / total)


def train_one(config, x_train, x_test, y_train, y_test, output_dir):
    rng = np.random.default_rng(config.seed)
    model = MLP(input_dim=x_train.shape[1], hidden1=256, hidden2=128, output_dim=10, rng=rng)
    optimizer = make_optimizer(config, model.params)
    total_steps = config.epochs * math.ceil(len(x_train) / config.batch_size)
    global_step = 0
    history = []
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        epoch_losses = []
        for xb, yb in iterate_batches(x_train, y_train, config.batch_size, rng):
            global_step += 1
            lr = current_lr(config.lr, config.scheduler, global_step, total_steps)
            logits = model.forward(xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = model.backward(grad_logits)
            optimizer.step(model.params, grads, lr, config.weight_decay)
            epoch_losses.append(loss)

        train_loss, train_acc = evaluate(model, x_train, y_train, config.batch_size)
        test_loss, test_acc = evaluate(model, x_test, y_test, config.batch_size)
        record = {
            "experiment": config.name,
            "optimizer": config.optimizer,
            "scheduler": config.scheduler,
            "epoch": epoch,
            "lr": current_lr(config.lr, config.scheduler, global_step, total_steps),
            "base_lr": config.lr,
            "weight_decay": config.weight_decay,
            "batch_train_loss": float(np.mean(epoch_losses)),
            "train_loss": train_loss,
            "test_loss": test_loss,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "elapsed_seconds": time.time() - start_time,
        }
        history.append(record)
        print(
            f"{config.name:24s} epoch {epoch:02d}/{config.epochs} "
            f"loss={test_loss:.4f} acc={test_acc:.4f} lr={record['lr']:.6g}",
            flush=True,
        )

    return history


def default_experiments(epochs, batch_size, seed):
    common = {"epochs": epochs, "batch_size": batch_size, "seed": seed}
    return [
        ExperimentConfig("sgd_fixed", "sgd", "fixed", lr=0.1, **common),
        ExperimentConfig("adam_fixed", "adam", "fixed", lr=1e-3, **common),
        ExperimentConfig("adamw_fixed", "adamw", "fixed", lr=1e-3, weight_decay=1e-4, **common),
        ExperimentConfig("sgd_cosine", "sgd", "cosine", lr=0.1, **common),
        ExperimentConfig("adam_cosine", "adam", "cosine", lr=1e-3, **common),
        ExperimentConfig("adamw_cosine", "adamw", "cosine", lr=1e-3, weight_decay=1e-4, **common),
        ExperimentConfig("adam_lr_3e-4_fixed", "adam", "fixed", lr=3e-4, **common),
        ExperimentConfig("adamw_wd_1e-2_fixed", "adamw", "fixed", lr=1e-3, weight_decay=1e-2, **common),
    ]


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(all_history):
    rows = []
    for name in sorted({row["experiment"] for row in all_history}):
        records = [row for row in all_history if row["experiment"] == name]
        final = records[-1]
        best = max(records, key=lambda row: row["test_accuracy"])
        rows.append(
            {
                "experiment": name,
                "optimizer": final["optimizer"],
                "scheduler": final["scheduler"],
                "base_lr": final["base_lr"],
                "weight_decay": final["weight_decay"],
                "final_train_loss": final["train_loss"],
                "final_test_loss": final["test_loss"],
                "final_train_accuracy": final["train_accuracy"],
                "final_test_accuracy": final["test_accuracy"],
                "best_test_accuracy": best["test_accuracy"],
                "best_epoch": best["epoch"],
                "elapsed_seconds": final["elapsed_seconds"],
            }
        )
    return rows


def plot_metric(all_history, metric, ylabel, path):
    plt.figure(figsize=(11, 7))
    for name in sorted({row["experiment"] for row in all_history}):
        records = [row for row in all_history if row["experiment"] == name]
        epochs = [row["epoch"] for row in records]
        values = [row[metric] for row in records]
        plt.plot(epochs, values, marker="o", linewidth=1.6, markersize=3, label=name)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(ylabel + " by Optimizer")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()



def parse_args():
    parser = argparse.ArgumentParser(description="NumPy MNIST optimizer comparison")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Use fewer samples and epochs for a short run.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for offline sanity checks.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 3)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = load_mnist(
        quick=args.quick,
        synthetic=args.synthetic,
        seed=args.seed,
        data_dir=Path("scikit_learn_data"),
    )
    print(f"train={x_train.shape}, test={x_test.shape}", flush=True)

    histories = []
    for config in default_experiments(args.epochs, args.batch_size, args.seed):
        histories.extend(train_one(config, x_train, x_test, y_train, y_test, args.output_dir))

    metric_fields = list(histories[0].keys())
    summary_rows = summarize(histories)
    summary_fields = list(summary_rows[0].keys())

    write_csv(args.output_dir / "metrics.csv", histories, metric_fields)
    write_csv(args.output_dir / "summary.csv", summary_rows, summary_fields)
    plot_metric(histories, "test_loss", "Test Loss", args.output_dir / "loss_curves.png")
    plot_metric(histories, "test_accuracy", "Test Accuracy", args.output_dir / "accuracy_curves.png")
    print(f"wrote results to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
