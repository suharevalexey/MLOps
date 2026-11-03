"""CPU and memory profiling for a trained classifier."""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import psutil
import torch

from myproject.config import load_params
from myproject.data import load_csv, make_loader
from myproject.models import SimpleClassifier
from myproject.trainer import Trainer


def profile_training(
    params: dict[str, Any],
    checkpoint: str | Path = "output/model.pt",
    output_dir: str | Path = "output/profile",
    debug: bool | None = None,
    active_steps: int | None = None,
) -> dict[str, Any]:
    """Profile optimizer steps, gradient health, and process memory usage."""
    data = params["data"]
    model_cfg = params["model"]
    train_cfg = params["train"]
    profile_cfg = params["profile"]
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    model = SimpleClassifier(
        in_features=int(model_cfg["in_features"]),
        num_classes=int(model_cfg["num_classes"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(cast(dict[str, torch.Tensor], state))
    trainer = Trainer(model=model, lr=float(train_cfg["lr"]))

    val_x, val_y = load_csv(data["val_path"])
    loader = make_loader(
        val_x,
        val_y,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
    )
    batches = list(loader)
    if not batches:
        raise ValueError("Validation loader produced no batches")

    warmup_steps = int(profile_cfg.get("warmup_steps", 1))
    active = int(profile_cfg.get("active_steps", 3))
    if active_steps is not None:
        active = int(active_steps)
        warmup_steps = 0
    if active <= 0:
        raise ValueError("active_steps must be positive")
    use_debug = bool(profile_cfg.get("debug", False)) if debug is None else debug

    trace_path = destination / "trace.json"
    schedule = torch.profiler.schedule(
        wait=0,
        warmup=warmup_steps,
        active=active,
        repeat=1,
    )
    process = psutil.Process()
    rss_samples_mb: list[float] = []
    active_durations: list[float] = []
    gradient_norms: list[float] = []
    non_finite_gradients = False

    if use_debug:
        torch.autograd.set_detect_anomaly(True)
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            schedule=schedule,
            record_shapes=True,
            profile_memory=True,
        ) as profiler:
            total_steps = warmup_steps + active
            for step in range(total_steps):
                x, y = batches[step % len(batches)]
                if step >= warmup_steps:
                    started = time.perf_counter()
                trainer.optimizer.zero_grad()
                output = trainer.model(x)
                loss = trainer.criterion(output, y)
                loss.backward()
                trainer.optimizer.step()
                if step >= warmup_steps:
                    active_durations.append(time.perf_counter() - started)
                    norms = [
                        float(parameter.grad.detach().norm().item())
                        for parameter in model.parameters()
                        if parameter.grad is not None
                    ]
                    gradient_norms.append(max(norms, default=0.0))
                    if not all(math.isfinite(norm) for norm in norms):
                        non_finite_gradients = True
                rss_samples_mb.append(process.memory_info().rss / (1024.0 * 1024.0))
                profiler.step()
    finally:
        if use_debug:
            torch.autograd.set_detect_anomaly(False)

    profiler.export_chrome_trace(str(trace_path))
    top_ops = [
        {
            "operator": event.key,
            "self_cpu_time_us": round(float(event.self_cpu_time_total), 2),
        }
        for event in sorted(
            profiler.key_averages(),
            key=lambda item: item.self_cpu_time_total,
            reverse=True,
        )[:10]
    ]
    summary: dict[str, Any] = {
        "device": "cpu",
        "warmup_steps": warmup_steps,
        "active_steps": active,
        "ms_per_active_step": round(
            1000.0 * sum(active_durations) / max(len(active_durations), 1), 4
        ),
        "peak_rss_mb": round(max(rss_samples_mb, default=0.0), 2),
        "max_gradient_norm": round(max(gradient_norms, default=0.0), 6),
        "non_finite_gradients": non_finite_gradients,
        "debug": use_debug,
        "trace_path": str(trace_path),
        "top_cpu_ops": top_ops,
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=4) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run the profiling stage with optional CLI overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true", help="enable anomaly detection")
    parser.add_argument("--steps", type=int, default=None, help="active steps override")
    args = parser.parse_args()
    summary = profile_training(
        load_params(),
        debug=True if args.debug else None,
        active_steps=args.steps,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
