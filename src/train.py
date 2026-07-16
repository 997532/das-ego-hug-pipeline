"""Single-GPU trainer for HUG flow matching.

It does not support DDP, EMA, or MuJoCo
validation. It trains PointNeXt, RGB-PC fusion, and the flow transformer while
keeping DINOv2 and MANO frozen.
"""

import json
import random
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.table import Table
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .dataloader.grasp_dataset import GraspDataset
from .models.grasp_model import GraspFlowModel
from .utils.compute_norm_stats import compute_norm_stats
from .utils.data_keys import NORM_STATS_FILE

console = Console()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def move_batch(batch: dict, device: torch.device, use_rgb: bool, use_depth: bool) -> dict:
    out = {
        "point_uv": batch["point_uv"].to(device, non_blocking=True),
        "camera_K": batch["camera_K"].to(device, non_blocking=True),
        "mano_params": batch["mano_params"].to(device, non_blocking=True),
    }
    if use_rgb:
        out["rgb"] = batch["rgb"].to(device, non_blocking=True)
    if use_depth:
        out["pcl_xyz"] = batch["pcl_xyz"].to(device, non_blocking=True)
        out["pcl_rgb"] = batch["pcl_rgb"].to(device, non_blocking=True)
    return out


def compute_loss(
    preds: dict,
    targets: dict,
    time_weight: torch.Tensor,
    lambda_v: float,
    lambda_3d: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_v = F.mse_loss(preds["params_norm"], targets["params_norm"])
    loss_3d_per_sample = F.l1_loss(
        preds["landmarks_3d"],
        targets["landmarks_3d"],
        reduction="none",
    ).mean(dim=(1, 2))
    loss_3d = (time_weight * loss_3d_per_sample).mean()
    loss = lambda_v * loss_v + lambda_3d * loss_3d
    metrics = {
        "loss": float(loss.detach().cpu()),
        "loss_v": float(loss_v.detach().cpu()),
        "loss_3d": float(loss_3d.detach().cpu()),
    }
    return loss, metrics


def make_dataset(cfg: DictConfig, split: str) -> Optional[GraspDataset]:
    data_cfg = cfg.trainer.data
    model_cfg = cfg.trainer.model
    if split == "train":
        dataset_path = Path(data_cfg.train_dataset_path)
        samples_filename = data_cfg.get("train_samples_filename")
    else:
        if data_cfg.get("val_dataset_path") is None:
            return None
        dataset_path = Path(data_cfg.val_dataset_path)
        samples_filename = data_cfg.get("val_samples_filename")

    return GraspDataset(
        str(dataset_path),
        split=split,
        use_rgb=model_cfg.get("use_rgb", True),
        use_depth=model_cfg.get("use_depth", True),
        samples_filename=samples_filename,
        n_points_input=data_cfg.get("n_points_input", 4096),
        pcl_crop_radius=data_cfg.get("pcl_crop_radius", 0.3),
    )


def build_optimizer(model: GraspFlowModel, cfg: DictConfig) -> torch.optim.Optimizer:
    train_cfg = cfg.trainer.train
    param_groups = []

    if getattr(model, "use_depth", False):
        param_groups.append(
            {
                "name": "pointnext",
                "params": list(model.depth_encoder.parameters()),
                "lr": train_cfg.pointnext_lr,
                "base_lr": train_cfg.pointnext_lr,
            }
        )

    other_params = list(model.fusion.parameters()) + list(model.flow.parameters())
    param_groups.append(
        {
            "name": "main",
            "params": other_params,
            "lr": train_cfg.lr,
            "base_lr": train_cfg.lr,
        }
    )

    return torch.optim.AdamW(param_groups, weight_decay=train_cfg.weight_decay)


def apply_warmup(optimizer: torch.optim.Optimizer, step: int, warmup_steps: int) -> None:
    scale = min(1.0, step / max(1, warmup_steps))
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * scale


def get_autocast_dtype(precision: str):
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def run_model(
    model: GraspFlowModel,
    batch: dict,
    train_cfg: DictConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    preds, targets, time_weight = model(
        point_uv=batch["point_uv"],
        camera_K=batch["camera_K"],
        gt_mano_params=batch["mano_params"],
        rgb=batch.get("rgb"),
        pcl_xyz=batch.get("pcl_xyz"),
        pcl_rgb=batch.get("pcl_rgb"),
    )
    return compute_loss(
        preds,
        targets,
        time_weight,
        lambda_v=train_cfg.lambda_v,
        lambda_3d=train_cfg.lambda_3d,
    )


@torch.no_grad()
def validate(
    model: GraspFlowModel,
    loader: Optional[DataLoader],
    device: torch.device,
    cfg: DictConfig,
) -> Optional[dict[str, float]]:
    if loader is None:
        return None

    model.eval()
    train_cfg = cfg.trainer.train
    model_cfg = cfg.trainer.model
    totals = {"loss": 0.0, "loss_v": 0.0, "loss_3d": 0.0}
    count = 0
    max_batches = train_cfg.get("val_batches")
    autocast_dtype = get_autocast_dtype(train_cfg.get("precision", "bf16"))

    for idx, raw_batch in enumerate(loader):
        if max_batches is not None and idx >= max_batches:
            break
        batch = move_batch(
            raw_batch,
            device,
            use_rgb=model_cfg.get("use_rgb", True),
            use_depth=model_cfg.get("use_depth", True),
        )
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=device.type == "cuda" and autocast_dtype is not None,
        ):
            _, metrics = run_model(model, batch, train_cfg)
        batch_size = batch["point_uv"].shape[0]
        for key in totals:
            totals[key] += metrics[key] * batch_size
        count += batch_size

    model.train()
    if count == 0:
        return None
    return {f"val_{key}": value / count for key, value in totals.items()}


def state_dict_cpu(module: torch.nn.Module) -> dict:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def save_checkpoint(
    model: GraspFlowModel,
    optimizer: torch.optim.Optimizer,
    cfg: DictConfig,
    norm_stats: dict,
    output_dir: Path,
    step: int,
    metrics: dict[str, float],
    is_last: bool = False,
) -> Path:
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / ("last.pt" if is_last else f"step_{step:07d}.pt")
    payload = {
        "model": state_dict_cpu(model),
        "optimizer": optimizer.state_dict(),
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "norm_stats": norm_stats,
        "step": step,
        "metrics": metrics,
        "weights_kind": "model",
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def log_metrics(step: int, metrics: dict[str, float], elapsed: float, optimizer) -> None:
    table = Table(title=f"step {step}", expand=False)
    table.add_column("metric", style="cyan")
    table.add_column("value", justify="right", style="green")
    for key, value in metrics.items():
        table.add_row(key, f"{value:.6f}")
    table.add_row("lr_main", f"{optimizer.param_groups[-1]['lr']:.3e}")
    table.add_row("sec", f"{elapsed:.2f}")
    console.print(table)


def load_or_compute_norm_stats(cfg: DictConfig) -> dict:
    train_cfg = cfg.trainer.train
    data_cfg = cfg.trainer.data
    norm_stats_path = Path(train_cfg.get("norm_stats_path", NORM_STATS_FILE))
    if norm_stats_path.exists():
        return json.loads(norm_stats_path.read_text())

    console.print(
        f"[yellow]{norm_stats_path} missing; computing stats from train dataset[/yellow]"
    )
    return compute_norm_stats(
        Path(data_cfg.train_dataset_path),
        samples_filename=data_cfg.get("train_samples_filename"),
        output_path=norm_stats_path,
    )


def main(config_path: Path = Path("configs/train.yaml")) -> None:
    cfg = OmegaConf.load(config_path)
    seed_everything(cfg.trainer.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.trainer.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, output_dir / "config.yaml")
    console.print(f"[cyan]device[/cyan] {device}")
    console.print(f"[cyan]output[/cyan] {output_dir}")

    norm_stats = load_or_compute_norm_stats(cfg)
    model = GraspFlowModel(cfg, norm_stats=norm_stats).to(device)
    model.train()

    train_dataset = make_dataset(cfg, "train")
    val_dataset = make_dataset(cfg, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.trainer.train.batch_size,
        shuffle=True,
        num_workers=cfg.trainer.data.get("num_workers", 4),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=cfg.trainer.train.batch_size,
            shuffle=False,
            num_workers=cfg.trainer.data.get("num_workers", 4),
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        if val_dataset is not None
        else None
    )

    optimizer = build_optimizer(model, cfg)
    train_iter = cycle(train_loader)
    train_cfg = cfg.trainer.train
    model_cfg = cfg.trainer.model
    autocast_dtype = get_autocast_dtype(train_cfg.get("precision", "bf16"))
    last_metrics = {}
    start_time = time.perf_counter()

    for step in range(1, train_cfg.steps + 1):
        apply_warmup(optimizer, step, train_cfg.warmup_steps)
        raw_batch = next(train_iter)
        batch = move_batch(
            raw_batch,
            device,
            use_rgb=model_cfg.get("use_rgb", True),
            use_depth=model_cfg.get("use_depth", True),
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=device.type == "cuda" and autocast_dtype is not None,
        ):
            loss, metrics = run_model(model, batch, train_cfg)

        loss.backward()
        grad_norm = clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        metrics["grad_norm"] = float(grad_norm.detach().cpu())
        last_metrics = metrics

        if step % train_cfg.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - start_time
            log_metrics(step, metrics, elapsed, optimizer)
            start_time = time.perf_counter()

        if val_loader is not None and step % train_cfg.val_every == 0:
            val_metrics = validate(model, val_loader, device, cfg)
            if val_metrics:
                last_metrics = {**last_metrics, **val_metrics}
                log_metrics(step, val_metrics, 0.0, optimizer)

        if step % train_cfg.checkpoint_every == 0:
            path = save_checkpoint(
                model,
                optimizer,
                cfg,
                norm_stats,
                output_dir,
                step,
                last_metrics,
            )
            console.print(f"[green]saved[/green] {path}")

        if train_cfg.get("keep_last", True) and step % train_cfg.checkpoint_every == 0:
            path = save_checkpoint(
                model,
                optimizer,
                cfg,
                norm_stats,
                output_dir,
                step,
                last_metrics,
                is_last=True,
            )
            console.print(f"[green]updated[/green] {path}")

    if train_cfg.get("keep_last", True) and train_cfg.steps % train_cfg.checkpoint_every != 0:
        path = save_checkpoint(
            model,
            optimizer,
            cfg,
            norm_stats,
            output_dir,
            train_cfg.steps,
            last_metrics,
            is_last=True,
        )
        console.print(f"[green]updated[/green] {path}")


if __name__ == "__main__":
    tyro.cli(main)
