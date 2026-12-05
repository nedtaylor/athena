#!/usr/bin/env python3
"""PyTorch equivalents of the Fortran benchmark protocols.

Each subcommand runs one protocol on CPU, MPS or CUDA and appends rows to a
CSV file using the same schema as the Fortran benchmarks.  Timings cover only
the training loop; model construction, data loading and evaluation are
excluded.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn

FIELDS = [
    "benchmark",
    "library",
    "device",
    "threads",
    "depth",
    "width",
    "params",
    "batch",
    "samples",
    "steps",
    "repeats",
    "train_s",
    "cpu_s",
    "samples_per_s",
    "steps_per_s",
    "us_per_step",
    "test_acc",
    "test_loss",
    "test_mse",
    "final_mse",
]

DENSE_CONFIGS = [
    (2, 1),
    (2, 2),
    (2, 4),
    (2, 8),
    (2, 16),
    (2, 32),
    (2, 64),
    (2, 128),
    (2, 256),
    (2, 512),
    (2, 1024),
    (1, 128),
    (4, 128),
    (8, 128),
]
MANUAL_CONFIGS = DENSE_CONFIGS + [(2, 2048), (2, 4096)]
BATCH_CONFIGS = [(2, 16), (2, 128), (2, 1024), (8, 128)]
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 128, 256]

NUM_SAMPLES = 2048
DENSE_BATCH = 32
DENSE_EPOCHS = 4
BATCH_EPOCHS = 4
BATCH_SAMPLES = NUM_SAMPLES * BATCH_EPOCHS

PINN_CONFIGS = [
    (4, 8),
    (4, 16),
    (4, 32),
    (4, 50),
    (4, 64),
    (4, 128),
    (2, 50),
    (6, 50),
    (8, 50),
]
PINN_N_F = 1000
PINN_N_0 = 200
PINN_N_B = 200
PINN_POINTS = PINN_N_F + PINN_N_0 + 2 * PINN_N_B
PINN_EPOCHS = 100
PINN_NU = float(np.float32(0.01) / np.float32(np.pi))


# ---------------------------------------------------------------------------
# Device and timing helpers
# ---------------------------------------------------------------------------


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync_device(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(fn, device: str):
    """Run fn and return (wall seconds, CPU seconds or None for accelerators)."""
    measure_cpu = device == "cpu"
    sync_device(device)
    cpu0 = time.process_time() if measure_cpu else None
    t0 = time.perf_counter()
    fn()
    sync_device(device)
    t1 = time.perf_counter()
    cpu1 = time.process_time() if measure_cpu else None
    return t1 - t0, (cpu1 - cpu0 if measure_cpu else None)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Model and data construction
# ---------------------------------------------------------------------------


def build_dense_mlp(depth: int, width: int) -> nn.Sequential:
    layers = []
    in_features = 784
    for _ in range(depth):
        layers.append(nn.Linear(in_features, width))
        layers.append(nn.ReLU())
        in_features = width
    layers.append(nn.Linear(in_features, 10))
    layers.append(nn.Softmax(dim=1))
    return nn.Sequential(*layers)


_SCALING_CACHE = {}


def generate_scaling_data():
    """Deterministic data from the Fortran 31-bit LCG, as float32 arrays."""
    modulus = 2147483648
    scale = np.float32(2147483648.0)
    two = np.float32(2.0)
    one = np.float32(1.0)

    x = np.empty((NUM_SAMPLES, 784), dtype=np.float32)
    state = 12345
    for j in range(NUM_SAMPLES):
        for i in range(784):
            state = (state * 1103515245 + 12345) % modulus
            x[j, i] = two * np.float32(state) / scale - one

    y = np.zeros((NUM_SAMPLES, 10), dtype=np.float32)
    y[np.arange(NUM_SAMPLES), np.arange(NUM_SAMPLES) % 10] = 1.0
    return torch.from_numpy(x), torch.from_numpy(y)


def get_scaling_data(device: str):
    if device not in _SCALING_CACHE:
        _SCALING_CACHE[device] = tuple(t.to(device) for t in generate_scaling_data())
    return _SCALING_CACHE[device]


def build_pinn(depth: int, width: int) -> nn.Sequential:
    layers = []
    in_features = 2
    for _ in range(depth):
        layers.append(nn.Linear(in_features, width))
        layers.append(nn.Tanh())
        in_features = width
    layers.append(nn.Linear(in_features, 1))
    model = nn.Sequential(*layers)
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_uniform_(
                layer.weight, mode="fan_in", nonlinearity="tanh"
            )
            layer.bias.data.fill_(1)
    return model


def generate_pinn_data():
    """Deterministic PINN data from the Fortran 31-bit LCG, as float32."""
    modulus = 2147483648
    scale = np.float32(2147483648.0)
    two = np.float32(2.0)
    one = np.float32(1.0)

    xf = np.empty((PINN_N_F, 2), dtype=np.float32)
    state = 12345
    for i in range(PINN_N_F):
        state = (state * 1103515245 + 12345) % modulus
        xf[i, 0] = two * np.float32(state) / scale - one
        state = (state * 1103515245 + 12345) % modulus
        xf[i, 1] = np.float32(state) / scale

    idx = np.arange(PINN_N_0, dtype=np.float32)
    x0 = idx * two / np.float32(PINN_N_0 - 1) - one
    t0 = np.zeros_like(x0)
    # Evaluate sin in float64 on the float32 argument, matching gfortran's
    # single-precision sin path exactly for this data.
    u0 = -np.sin((np.float32(np.pi) * x0).astype(np.float64)).astype(np.float32)

    tb = np.arange(PINN_N_B, dtype=np.float32) / np.float32(PINN_N_B - 1)
    xb_left = np.full(PINN_N_B, -1.0, dtype=np.float32)
    xb_right = np.full(PINN_N_B, 1.0, dtype=np.float32)

    return {
        "X_f": torch.from_numpy(xf),
        "X_0": torch.from_numpy(np.stack([x0, t0], axis=1)),
        "u0": torch.from_numpy(u0.reshape(-1, 1)),
        "X_b_left": torch.from_numpy(np.stack([xb_left, tb], axis=1)),
        "X_b_right": torch.from_numpy(np.stack([xb_right, tb], axis=1)),
    }


_PINN_CACHE = {}


def get_pinn_data(device: str):
    if device not in _PINN_CACHE:
        tensors = generate_pinn_data()
        _PINN_CACHE[device] = {
            "X_f": tensors["X_f"].to(device).requires_grad_(True),
            "X_0": tensors["X_0"].to(device),
            "u0": tensors["u0"].to(device),
            "X_b_left": tensors["X_b_left"].to(device),
            "X_b_right": tensors["X_b_right"].to(device),
        }
    return _PINN_CACHE[device]


def load_mnist_split(path: str, rows: int):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.loadtxt(path, delimiter=",", max_rows=rows, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[0] < rows:
        raise ValueError(f"{path}: expected {rows} rows, found {data.shape[0]}")
    if data.shape[1] != 785:
        raise ValueError(f"{path}: expected 785 columns, found {data.shape[1]}")
    labels = data[:, 0].astype(np.int64)
    pixels = data[:, 1:] / np.float32(255.0)
    return pixels, labels


def to_one_hot(labels: np.ndarray, device: str) -> torch.Tensor:
    tensor = torch.from_numpy(labels.copy()).to(device)
    onehot = torch.zeros((labels.shape[0], 10), dtype=torch.float32, device=device)
    onehot[torch.arange(labels.shape[0], device=device), tensor] = 1.0
    return onehot


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------


def emit_row(output: str, row: dict) -> None:
    row = dict(row)
    row.setdefault("threads", torch.get_num_threads())
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    needs_header = not os.path.exists(output) or os.path.getsize(output) == 0
    with open(output, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)

    parts = [f"{key}={row[key]}" for key in FIELDS if row.get(key, "") != ""]
    print("RESULT " + " ".join(parts))


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------


def time_batched(model, x, y, batch_size, epochs, lr, device):
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)
    n = x.shape[0]

    def train():
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=x.device)
            for start in range(0, n, batch_size):
                batch = perm[start : start + batch_size]
                xb = x[batch]
                yb = y[batch]
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

    return timed(train, device)


def time_manual(model, x, y, lr, device):
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)
    n = x.shape[0]

    def train():
        model.train()
        for i in range(n):
            xb = x[i : i + 1]
            yb = y[i : i + 1]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    return timed(train, device)


def pinn_loss(model, data):
    """Burgers composite loss: PDE residual + initial + boundary."""
    X_f = data["X_f"]
    x = X_f[:, 0:1]
    t = X_f[:, 1:2]
    u = model(torch.cat([x, t], dim=1))
    ones = torch.ones_like(u)
    u_x = torch.autograd.grad(
        u, x, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]
    u_t = torch.autograd.grad(
        u, t, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]
    u_xx = torch.autograd.grad(
        u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True
    )[0]

    f_pred = u_t + u * u_x - PINN_NU * u_xx
    loss_f = torch.mean(f_pred**2)

    u0_pred = model(data["X_0"])
    loss_0 = torch.mean((u0_pred - data["u0"]) ** 2)

    u_left = model(data["X_b_left"])
    u_right = model(data["X_b_right"])
    loss_b = torch.mean(u_left**2) + torch.mean(u_right**2)
    return loss_f + loss_0 + loss_b


def time_pinn(model, data, device):
    """Time 100 full-batch Adam epochs; also return the final loss."""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8
    )
    state = {"loss": None}

    def train():
        model.train()
        for _ in range(PINN_EPOCHS):
            optimizer.zero_grad()
            loss = pinn_loss(model, data)
            loss.backward()
            optimizer.step()
            state["loss"] = float(loss.detach().cpu())

    try:
        train_s, cpu_s = timed(train, device)
    except RuntimeError as exc:
        if device in ("mps", "cuda"):
            raise RuntimeError(
                f"PINN training failed on device {device!r}; this protocol "
                f"requires second-order autograd for u_xx: {exc}"
            ) from exc
        raise
    return train_s, cpu_s, state["loss"]


def evaluate(model, x, y, labels, device, batch_size=256):
    criterion = nn.MSELoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    total = x.shape[0]
    with torch.no_grad():
        for start in range(0, total, batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            lb = labels[start : start + batch_size]
            out = model(xb)
            total_loss += criterion(out, yb).item() * xb.shape[0]
            correct += (out.argmax(dim=1) == lb).sum().item()
    return correct / total, total_loss / total


def median_or_none(values):
    return statistics.median(values) if values else None


def repeat_training(build_model, train, repeats):
    """Run a fresh, identically seeded model per repeat; return medians."""
    times, cpus = [], []
    params = None
    for _ in range(repeats):
        torch.manual_seed(42)
        model = build_model()
        params = count_parameters(model)
        train_s, cpu_s = train(model)
        times.append(train_s)
        if cpu_s is not None:
            cpus.append(cpu_s)
    return params, statistics.median(times), median_or_none(cpus)


def repeat_pinn(build_model, data, device, repeats):
    """Fresh seeded PINN per repeat; return median time and last loss."""
    times, cpus = [], []
    params = None
    final_loss = None
    for _ in range(repeats):
        torch.manual_seed(42)
        model = build_model()
        params = count_parameters(model)
        train_s, cpu_s, final_loss = time_pinn(model, data, device)
        times.append(train_s)
        if cpu_s is not None:
            cpus.append(cpu_s)
    return params, statistics.median(times), median_or_none(cpus), final_loss


def blank(value):
    return "" if value is None else value


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def run_dense_scaling(args, device, output):
    x, y = get_scaling_data(device)
    samples, steps = NUM_SAMPLES, 256
    for depth, width in DENSE_CONFIGS:
        params, train_s, cpu_s = repeat_training(
            lambda: build_dense_mlp(depth, width).to(device),
            lambda model: time_batched(
                model, x, y, DENSE_BATCH, DENSE_EPOCHS, 0.001, device
            ),
            args.repeats,
        )
        emit_row(
            output,
            {
                "benchmark": "dense_scaling",
                "library": "pytorch",
                "device": device,
                "depth": depth,
                "width": width,
                "params": params,
                "batch": DENSE_BATCH,
                "samples": samples,
                "steps": steps,
                "repeats": args.repeats,
                "train_s": train_s,
                "cpu_s": blank(cpu_s),
                "samples_per_s": samples * DENSE_EPOCHS / train_s,
            },
        )


def run_batch_scaling(args, device, output):
    x, y = get_scaling_data(device)
    for depth, width in BATCH_CONFIGS:
        for batch in BATCH_SIZES:
            steps = BATCH_SAMPLES // batch
            params, train_s, cpu_s = repeat_training(
                lambda: build_dense_mlp(depth, width).to(device),
                lambda model: time_batched(
                    model, x, y, batch, BATCH_EPOCHS, 0.001, device
                ),
                args.repeats,
            )
            emit_row(
                output,
                {
                    "benchmark": "batch_scaling",
                    "library": "pytorch",
                    "device": device,
                    "depth": depth,
                    "width": width,
                    "params": params,
                    "batch": batch,
                    "samples": NUM_SAMPLES,
                    "steps": steps,
                    "repeats": args.repeats,
                    "train_s": train_s,
                    "cpu_s": blank(cpu_s),
                    "samples_per_s": BATCH_SAMPLES / train_s,
                    "steps_per_s": steps / train_s,
                },
            )


def run_manual_scaling(args, device, output):
    x, y = get_scaling_data(device)
    steps = NUM_SAMPLES
    for depth, width in MANUAL_CONFIGS:
        params, train_s, cpu_s = repeat_training(
            lambda: build_dense_mlp(depth, width).to(device),
            lambda model: time_manual(model, x, y, 0.001, device),
            args.repeats,
        )
        emit_row(
            output,
            {
                "benchmark": "manual_scaling",
                "library": "pytorch",
                "device": device,
                "depth": depth,
                "width": width,
                "params": params,
                "batch": 1,
                "samples": NUM_SAMPLES,
                "steps": steps,
                "repeats": args.repeats,
                "train_s": train_s,
                "cpu_s": blank(cpu_s),
                "samples_per_s": steps / train_s,
                "us_per_step": 1e6 * train_s / steps,
            },
        )


def run_pinn_scaling(args, device, output):
    data = get_pinn_data(device)
    for depth, width in PINN_CONFIGS:
        expected = (depth - 1) * width**2 + (depth + 3) * width + 1
        params, train_s, cpu_s, final_loss = repeat_pinn(
            lambda: build_pinn(depth, width).to(device),
            data,
            device,
            args.repeats,
        )
        if params != expected:
            raise RuntimeError(
                f"PINN parameter count mismatch for depth={depth}, width={width}: "
                f"{params} != {expected}"
            )
        emit_row(
            output,
            {
                "benchmark": "pinn_scaling",
                "library": "pytorch",
                "device": device,
                "depth": depth,
                "width": width,
                "params": params,
                "batch": 1,
                "samples": PINN_POINTS,
                "steps": PINN_EPOCHS,
                "repeats": args.repeats,
                "train_s": train_s,
                "cpu_s": blank(cpu_s),
                "samples_per_s": PINN_POINTS * PINN_EPOCHS / train_s,
                "test_loss": final_loss,
            },
        )


def run_dense_mnist(args, device, output):
    if not mnist_available(args.data_dir):
        raise FileNotFoundError(
            f"MNIST data not found at {args.data_dir}/MNIST_train.txt; skipping dense MNIST"
        )
    n_train = 49984
    pixels, labels = load_mnist_split(
        os.path.join(args.data_dir, "MNIST_train.txt"), n_train
    )
    test_pixels, test_labels = load_mnist_split(
        os.path.join(args.data_dir, "MNIST_test.txt"), 10000
    )

    x = torch.from_numpy(pixels).to(device)
    y = to_one_hot(labels, device)
    xt = torch.from_numpy(test_pixels).to(device)
    yt = to_one_hot(test_labels, device)
    labels_t = torch.from_numpy(test_labels).to(device)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(784, 100),
        nn.ReLU(),
        nn.Linear(100, 10),
        nn.Softmax(dim=1),
    ).to(device)
    params = count_parameters(model)
    train_s, cpu_s = time_batched(model, x, y, 32, 1, 0.5, device)
    test_acc, test_loss = evaluate(model, xt, yt, labels_t, device)

    emit_row(
        output,
        {
            "benchmark": "dense_mnist",
            "library": "pytorch",
            "device": device,
            "params": params,
            "batch": 32,
            "samples": n_train,
            "steps": 1562,
            "repeats": 1,
            "train_s": train_s,
            "cpu_s": blank(cpu_s),
            "samples_per_s": n_train / train_s,
            "test_acc": test_acc,
            "test_loss": test_loss,
        },
    )


def run_mnist(args, device, output):
    if not mnist_available(args.data_dir):
        raise FileNotFoundError(
            f"MNIST data not found at {args.data_dir}/MNIST_train.txt; skipping MNIST"
        )
    n_train = 50000
    pixels, labels = load_mnist_split(
        os.path.join(args.data_dir, "MNIST_train.txt"), n_train
    )
    test_pixels, test_labels = load_mnist_split(
        os.path.join(args.data_dir, "MNIST_test.txt"), 10000
    )

    x = torch.from_numpy(pixels.reshape(-1, 1, 28, 28)).to(device)
    y = to_one_hot(labels, device)
    xt = torch.from_numpy(test_pixels.reshape(-1, 1, 28, 28)).to(device)
    yt = to_one_hot(test_labels, device)
    labels_t = torch.from_numpy(test_labels).to(device)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 13 * 13, 100),
        nn.ReLU(),
        nn.Linear(100, 10),
        nn.Softmax(dim=1),
    ).to(device)
    params = count_parameters(model)
    train_s, cpu_s = time_batched(model, x, y, 32, 1, 0.005, device)
    test_acc, test_loss = evaluate(model, xt, yt, labels_t, device)

    emit_row(
        output,
        {
            "benchmark": "mnist",
            "library": "pytorch",
            "device": device,
            "params": params,
            "batch": 32,
            "samples": n_train,
            "steps": 1563,
            "repeats": 1,
            "train_s": train_s,
            "cpu_s": blank(cpu_s),
            "samples_per_s": n_train / train_s,
            "test_acc": test_acc,
            "test_loss": test_loss,
        },
    )


def run_simple(args, device, output):
    x = torch.tensor([[0.2, 0.4, 0.6]], dtype=torch.float32, device=device)
    y = torch.tensor([[0.123456, 0.246802]], dtype=torch.float32, device=device)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(3, 5),
        nn.Tanh(),
        nn.Linear(5, 2),
        nn.Sigmoid(),
    ).to(device)
    params = count_parameters(model)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.0)

    def train():
        model.train()
        for _ in range(501):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    train_s, cpu_s = timed(train, device)
    with torch.no_grad():
        final_mse = criterion(model(x), y).item()

    emit_row(
        output,
        {
            "benchmark": "simple",
            "library": "pytorch",
            "device": device,
            "params": params,
            "batch": 1,
            "samples": 501,
            "steps": 501,
            "repeats": 1,
            "train_s": train_s,
            "cpu_s": blank(cpu_s),
            "samples_per_s": 501 / train_s,
            "final_mse": final_mse,
        },
    )


def run_sine(args, device, output):
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(1, 5),
        nn.Tanh(),
        nn.Linear(5, 1),
        nn.Sigmoid(),
    ).to(device)
    params = count_parameters(model)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.0)
    two_pi = 2.0 * math.pi

    # Re-seed after construction so the random sample sequence is repeatable.
    torch.manual_seed(42)

    def train():
        model.train()
        for _ in range(100001):
            x = torch.rand(1, dtype=torch.float32, device=device) * two_pi
            y = (torch.sin(x) + 1.0) / 2.0
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    train_s, cpu_s = timed(train, device)

    with torch.no_grad():
        xt = (
            torch.arange(30, dtype=torch.float32, device=device)
            * (two_pi / 30.0)
        ).unsqueeze(1)
        yt = (torch.sin(xt) + 1.0) / 2.0
        test_mse = criterion(model(xt), yt).item()

    emit_row(
        output,
        {
            "benchmark": "sine",
            "library": "pytorch",
            "device": device,
            "params": params,
            "batch": 1,
            "samples": 100001,
            "steps": 100001,
            "repeats": 1,
            "train_s": train_s,
            "cpu_s": blank(cpu_s),
            "samples_per_s": 100001 / train_s,
            "test_mse": test_mse,
        },
    )


def mnist_available(data_dir: str) -> bool:
    return os.path.exists(os.path.join(data_dir, "MNIST_train.txt")) and os.path.exists(
        os.path.join(data_dir, "MNIST_test.txt")
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def add_common_arguments(parser: argparse.ArgumentParser, suppress: bool) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda", "auto"],
        default=default if suppress else "cpu",
        help="device to run on (auto prefers MPS, then CUDA, then CPU)",
    )
    parser.add_argument(
        "--output",
        default=default,
        help="CSV output path (default: results/pytorch_<device>.csv)",
    )
    parser.add_argument(
        "--data-dir",
        default=default if suppress else "../../../MNIST-txt",
        help="directory containing MNIST_train.txt and MNIST_test.txt",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=default if suppress else 3,
        help="repeats for the scaling benchmarks (median reported)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default if suppress else 1,
        help="torch CPU thread count",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, suppress=False)

    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("dense-scaling", "dense depth/width scaling sweep"),
        ("batch-scaling", "dense batch-size sweep"),
        ("manual-scaling", "dense batch-1 manual forward/backward/update sweep"),
        ("pinn-scaling", "Burgers PINN depth/width scaling sweep"),
        ("dense-mnist", "one-epoch fully connected MNIST"),
        ("mnist", "one-epoch convolutional MNIST"),
        ("simple", "simple function fit"),
        ("sine", "sine function fit"),
        ("all", "run every benchmark"),
    ]:
        subparser = subparsers.add_parser(name, help=help_text)
        add_common_arguments(subparser, suppress=True)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    print(f"Selected device: {device}")
    output = args.output or f"results/pytorch_{device}.csv"

    commands = {
        "dense-scaling": run_dense_scaling,
        "batch-scaling": run_batch_scaling,
        "manual-scaling": run_manual_scaling,
        "pinn-scaling": run_pinn_scaling,
        "dense-mnist": run_dense_mnist,
        "mnist": run_mnist,
        "simple": run_simple,
        "sine": run_sine,
    }

    if args.command == "all":
        if not mnist_available(args.data_dir):
            print(
                f"MNIST data not found at {args.data_dir}/MNIST_train.txt; "
                "skipping MNIST benchmarks",
                file=sys.stderr,
            )
        for name in [
            "simple",
            "sine",
            "dense-scaling",
            "batch-scaling",
            "manual-scaling",
            "pinn-scaling",
        ]:
            commands[name](args, device, output)
        if mnist_available(args.data_dir):
            commands["dense-mnist"](args, device, output)
            commands["mnist"](args, device, output)
        return 0

    try:
        commands[args.command](args, device, output)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
