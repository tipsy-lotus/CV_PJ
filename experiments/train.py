import argparse
import csv
import hashlib
import logging
import math
import json
from pathlib import Path
from time import perf_counter

import torch
import yaml
from tqdm import tqdm

from constants import CLASSES, IGNORE_INDEX
from datasets.data import SyntheWorld, choose_pairs, read_pairs
from losses.segmentation import segmentation_loss
from models.unet import build_model
from experiments.runtime import (
    amp_enabled, device_for, evaluate, make_loader, read_config, replace_json,
    save_checkpoint, seed_everything,
)


def train_epoch(model, loader, optimizer, scaler, config, device, epoch, *, diagnostics=None):
    model.train()
    total_loss = torch.zeros((), device=device)
    consistency = None
    options = config.get('scale_consistency', {})
    if (options.get('enabled') and options.get('probability', 0) > 0
            and options.get('weight', 0) > 0 and options.get('scale', 1) < 1):
        from experiments.scale_consistency import ScaleConsistency
        consistency = ScaleConsistency(config, epoch)
    main_total = torch.zeros((), device=device) if diagnostics is not None else None
    auxiliary_total = torch.zeros((), device=device) if diagnostics is not None else None
    attempts = 0
    count = 0
    for images, targets in tqdm(loader, desc=f"train {epoch}", leave=False):
        if not (targets != IGNORE_INDEX).any():
            continue
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            output = model(images)
        loss_options = config["loss"]
        if isinstance(output, dict):
            from losses.boundary import boundary_loss
            loss = segmentation_loss(output["logits"], targets, loss_options)
            loss += loss_options["boundary_weight"] * boundary_loss(output["boundary"], targets)
        elif isinstance(output, tuple):
            logits, aux = output
            loss = segmentation_loss(logits, targets, loss_options)
            loss += loss_options["aux_weight"] * segmentation_loss(aux, targets, loss_options)
        else:
            loss = segmentation_loss(output, targets, loss_options)
        scaler.scale(loss).backward()
        report_loss = loss.detach()
        if diagnostics is not None:
            main_total += loss.detach() * len(images)
        if consistency is not None:
            # The main graph has been freed; its detached logits anchor the extra view.
            auxiliary = consistency.loss(model, images, targets, output, scaler.is_enabled())
            if auxiliary is not None:
                scaler.scale(auxiliary).backward()
                report_loss = report_loss + auxiliary.detach()
                if diagnostics is not None:
                    auxiliary_total += auxiliary.detach() * len(images)
        scaler.step(optimizer)
        scaler.update()
        attempts += 1
        total_loss += report_loss * len(images)
        count += len(images)
    if not count:
        raise ValueError("Training epoch contains no labeled pixels")
    if diagnostics is not None:
        diagnostics.update(consistency.stats if consistency is not None else {})
        diagnostics.update(main_images=count, optimizer_step_attempts=attempts,
                           main_loss=main_total.item()/count,
                           weighted_auxiliary_loss=auxiliary_total.item()/count)
    return total_loss.item() / count


def learning_rate(epoch, training):
    warmup = training["warmup_epochs"]
    peak = training["learning_rate"]
    if epoch <= warmup:
        return peak * epoch / warmup
    progress = (epoch - warmup - 1) / max(1, training["epochs"] - warmup - 1)
    # A nonzero floor keeps the last epoch trainable.
    return peak * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


def write_history(output, history):
    temporary = output / "metrics.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(output / "metrics.csv")


def main():
    parser = argparse.ArgumentParser(description="Train a four-class SyntheWorld baseline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume last_checkpoint.pth in the run directory")
    parser.add_argument("--stop-after-epoch", type=int, help="Save and exit at an epoch boundary without changing the schedule")
    for option in ("epochs", "warmup-epochs", "batch-size", "workers", "size", "train-limit", "val-limit"):
        parser.add_argument(f"--{option}", type=int)
    args = parser.parse_args()
    config = read_config(args.config)
    training = config["training"]
    for key in ("epochs", "warmup_epochs", "batch_size", "workers"):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if args.size is not None:
        config["data"]["size"] = args.size
    if args.data_root is not None:
        config["data"]["root"] = str(args.data_root)
    if not 0 <= training["warmup_epochs"] <= training["epochs"] or training["epochs"] < 1:
        parser.error("Require epochs >= 1 and 0 <= warmup-epochs <= epochs")
    if training["batch_size"] < 2 or training["workers"] < 0:
        parser.error("Require batch-size >= 2 and workers >= 0")
    size = config["data"]["size"]
    if size < 64 or size % 32:
        parser.error("Size must be a multiple of 32 and at least 64")
    if not 0 < config["data"]["crop_min_scale"] <= 1:
        parser.error("Crop minimum scale must be in (0, 1]")
    from experiments.config import validate_config
    validate_config(config)  # Validate resolved CLI geometry/schedule as well as the YAML.

    seed = config["experiment"]["seed"]
    seed_everything(seed)
    device = device_for(args.device)
    root = Path(config["data"]["root"])
    splits = read_pairs(root)
    train_pairs = choose_pairs(splits["train"], args.train_limit, seed)
    val_pairs = choose_pairs(splits["validation"], args.val_limit, seed)
    if len(train_pairs) < 2:
        parser.error("At least two training samples are needed")
    config["data"].update({
        "train_count": len(train_pairs), "val_count": len(val_pairs),
        "manifest_sha256": hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest(),
    })
    from datasets.target_crop import build_training_dataset
    train_set = build_training_dataset(train_pairs, config)
    if config.get("class_scale", {}).get("enabled"):
        from experiments.prepare_c import prepare_c
        prepare_c(train_set, config, root)
    val_set = SyntheWorld(val_pairs, size)
    val_loader = make_loader(val_set, config, device)
    output = args.output or Path("outputs") / config["experiment"]["name"]
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled(config, device))
    last = output / "last_checkpoint.pth"
    best = output / "best_checkpoint.pth"
    history = []
    best_mean_dice = -math.inf
    best_epoch = 0
    best_results = None
    legacy_resume = False
    if args.resume:
        checkpoint = torch.load(last, weights_only=True, map_location="cpu")
        if checkpoint["config"] != config or checkpoint["amp"] != scaler.is_enabled():
            parser.error("Resume requires the same resolved configuration and AMP mode")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        best_epoch = checkpoint["best_epoch"]
        best_results = checkpoint["best_results"]
        best_mean_dice = best_results["mean_dice"]
        legacy_resume = "best_mean_dice" not in checkpoint
        saved_epoch = checkpoint["epoch"]
        if legacy_resume and history[-1]["mean_dice"] > best_mean_dice:
            # Legacy runs retain only the mIoU-best weights and the latest weights.
            best_epoch = saved_epoch
            best_results = evaluate(model, val_loader, config, device, with_loss=True)
            best_mean_dice = best_results["mean_dice"]
        if best_epoch != saved_epoch and not best.is_file():
            parser.error("The saved best checkpoint is missing")
        if legacy_resume:
            checkpoint.pop("best_miou")
            checkpoint.update(best_epoch=best_epoch, best_mean_dice=best_mean_dice,
                              best_results=best_results)
            save_checkpoint(last, checkpoint)
        if best_epoch == saved_epoch:
            save_checkpoint(best, {key: checkpoint[key] for key in ("model", "config", "epoch")})
        del checkpoint
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(output / "train.log", encoding="utf-8"), logging.StreamHandler()],
    )
    from experiments.provenance import provenance, git_state, training_git_record
    process_provenance = provenance()
    replace_json(output / ("resume_environment.json" if args.resume else "environment.json"), process_provenance)
    initial_path = output / "environment.json"
    initial_provenance = json.loads(initial_path.read_text(encoding="utf-8")) if initial_path.exists() else {}
    if hasattr(train_set, "sampling_diagnostics"):
        replace_json(output / "sampling_diagnostics.json", train_set.sampling_diagnostics)
    params = sum(parameter.numel() for parameter in model.parameters())
    logging.info("%s | %s | %s parameters | train=%s val=%s | seed=%s",
                 config["model"]["name"], device, params, len(train_pairs), len(val_pairs), seed)
    if legacy_resume:
        logging.info("Resumed a run previously selected by mIoU. Historical mean Dice selection "
                     "uses the retained checkpoints. Starting best=%.4f at epoch %d.",
                     best_mean_dice, best_epoch)
    if history:
        write_history(output, history)
    for epoch in range(len(history) + 1, training["epochs"] + 1):
        epoch_start = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_seed = seed + epoch
        seed_everything(epoch_seed)
        train_loader = make_loader(train_set, config, device, train_seed=epoch_seed)
        if hasattr(train_set, "sampling_probability"):
            from experiments.prepare_c import epoch_exposure
            replace_json(output / f"sampling_epoch_{epoch}.json", epoch_exposure(train_set, train_loader, epoch_seed))
        rate = learning_rate(epoch, training)
        for group in optimizer.param_groups:
            group["lr"] = rate
        from experiments.scale_consistency import enabled as consistency_enabled
        diagnostics = {} if consistency_enabled(config) or training.get('record_diagnostics', False) else None
        train_loss = train_epoch(model, train_loader, optimizer, scaler, config, device, epoch,
                                 diagnostics=diagnostics)
        scores = evaluate(model, val_loader, config, device, with_loss=True)
        elapsed = perf_counter() - epoch_start
        row = {
            "epoch": epoch, "lr": rate, "train_loss": train_loss, "val_loss": scores["loss"],
            "miou": scores["miou"], "mean_dice": scores["mean_dice"],
            "pixel_accuracy": scores["pixel_accuracy"], "boundary_f1": scores["boundary_f1"],
            "seconds": elapsed,
        }
        row.update({f"iou_{name}": scores["class_iou"][name] for name in CLASSES})
        row.update({f"dice_{name}": scores["class_dice"][name] for name in CLASSES})
        row["peak_cuda_mb"] = torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else 0
        if "small_region_f1" in scores:
            row["small_region_f1"] = scores["small_region_f1"]
        if diagnostics is not None:
            row.update(train_main_loss=diagnostics['main_loss'],
                       train_weighted_auxiliary_loss=diagnostics['weighted_auxiliary_loss'],
                       optimizer_step_attempts=diagnostics['optimizer_step_attempts'],
                       auxiliary_batches=diagnostics.get('auxiliary_batches', 0))
            replace_json(output / f"training_diagnostics_epoch_{epoch}.json", diagnostics)
        history.append(row)
        improved = scores["mean_dice"] > best_mean_dice
        if improved:
            best_mean_dice, best_epoch, best_results = scores["mean_dice"], epoch, scores
        save_checkpoint(last, {
            "model": model.state_dict(), "config": config, "epoch": epoch, "amp": scaler.is_enabled(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history,
            "best_epoch": best_epoch, "best_mean_dice": best_mean_dice, "best_results": best_results,
        })
        if improved:
            save_checkpoint(best, {"model": model.state_dict(), "config": config, "epoch": epoch})
        write_history(output, history)
        logging.info("epoch=%d train_loss=%.4f val_mean_dice=%.4f val_mIoU=%.4f time=%.1fs",
                     epoch, train_loss, scores["mean_dice"], scores["miou"], elapsed)
        if epoch < training["epochs"] and ((args.stop_after_epoch is not None and epoch >= args.stop_after_epoch) or (output / "STOP_AFTER_EPOCH").exists()):
            logging.info("Stopped after saved epoch %d; use --resume with the same configuration", epoch)
            return

    replace_json(output / "final_results.json", {
        "model": config["model"], "parameters": params, "seed": seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        **training_git_record(process_provenance, initial_provenance, git_state()),
        "selection_metric": "mean_dice", "best_mean_dice": best_mean_dice,
        "best_epoch": best_epoch, "validation": best_results,
        "total_seconds": sum(row["seconds"] for row in history),
    })
    logging.info("Best validation mean Dice %.4f at epoch %d | %s", best_mean_dice, best_epoch, output)


if __name__ == "__main__":
    main()
