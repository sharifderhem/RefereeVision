from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

from .config import save_config
from .dataset import SoccerNetFoulDataset, multi_view_collate
from .metrics import classification_metrics, save_evaluation_artifacts, trainer_metrics
from .model import build_model
from .runtime import (
    environment_info,
    experiment_id,
    new_run_id,
    set_reproducibility,
    source_provenance,
    write_json,
)
from .transforms import VideoTransform


class WeightedLossTrainer(Trainer):
    def __init__(self, class_weights: list[float] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_accepts_loss_kwargs = False
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        outputs = model(pixel_values=inputs["pixel_values"], clip_counts=inputs["clip_counts"])
        weights = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels.to(outputs.logits.device), weight=weights)
        return (loss, outputs) if return_outputs else loss


class LiveMetricsCallback(TrainerCallback):
    def __init__(self, output_dir: Path, run_metadata: dict) -> None:
        self.output_dir = output_dir
        self.run_metadata = run_metadata
        self.history = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        self.history.append({"epoch": state.epoch, **(metrics or {})})
        write_json(
            self.output_dir / "live_metrics.json",
            {**self.run_metadata, "epoch_history": self.history},
        )


class FreezeBackboneCallback(TrainerCallback):
    def __init__(self, freeze_epochs: int) -> None:
        self.freeze_epochs = freeze_epochs
        self.frozen = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is not None and self.freeze_epochs > 0:
            model.freeze_backbone()
            self.frozen = True

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is not None and self.frozen and state.epoch >= self.freeze_epochs:
            model.unfreeze_backbone()
            self.frozen = False


def balanced_weights(dataset: SoccerNetFoulDataset, num_labels: int) -> list[float]:
    counts = np.bincount([sample["label"] for sample in dataset.samples], minlength=num_labels)
    if np.any(counts == 0):
        raise ValueError(f"Cannot compute balanced weights with empty classes: {counts.tolist()}")
    weights = len(dataset) / (num_labels * counts)
    return weights.astype(float).tolist()


def run_training(
    config: dict,
    init_checkpoint: str | None = None,
    resume_from_checkpoint: str | None = None,
    limit: int | None = None,
    max_steps: int | None = None,
    output_dir: str | None = None,
) -> tuple[Path, dict]:
    training_config = config["training"]
    if max_steps is not None:
        training_config["max_steps"] = max_steps
    output_root = Path(output_dir or training_config["output_dir"]).expanduser().resolve()
    training_config["output_dir"] = str(output_root)
    experiment_name = experiment_id(config)
    seed = training_config["seed"]
    run_dir = output_root / experiment_name / f"seed-{seed}" / new_run_id()
    checkpoint_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=False)

    set_reproducibility(training_config["seed"], training_config["deterministic"])
    train_dataset = SoccerNetFoulDataset(
        config["data"]["root"],
        config["data"]["splits"]["train"],
        config["video"]["num_frames"],
        VideoTransform(config, is_train=True),
        limit,
    )
    validation_dataset = SoccerNetFoulDataset(
        config["data"]["root"],
        config["data"]["splits"]["validation"],
        config["video"]["num_frames"],
        VideoTransform(config, is_train=False),
        limit,
    )
    if not train_dataset or not validation_dataset:
        raise ValueError("Training and validation splits must both contain labelled actions")

    weights = training_config["class_weights"]
    if weights == "balanced":
        weights = balanced_weights(train_dataset, len(config["model"]["labels"]))
        training_config["class_weights"] = weights

    model = build_model(config, checkpoint=init_checkpoint)
    run_metadata = {
        "run_id": run_dir.name,
        "experiment": experiment_name,
        "baseline": config.get("experiment", {}).get("baseline"),
        "seed": seed,
        **source_provenance(config),
        "environment": environment_info(),
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "class_weights": weights,
        "initial_checkpoint": init_checkpoint or config["model"]["name"],
    }
    save_config(config, run_dir / "resolved_config.yaml")
    write_json(run_dir / "environment.json", run_metadata["environment"])
    write_json(
        run_dir / "dataset.json",
        {"train": train_dataset.stats, "validation": validation_dataset.stats},
    )

    use_cuda = torch.cuda.is_available()
    arguments = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=training_config["epochs"],
        max_steps=training_config["max_steps"],
        per_device_train_batch_size=training_config["train_batch_size"],
        per_device_eval_batch_size=training_config["eval_batch_size"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        warmup_steps=training_config["warmup_steps"],
        fp16=training_config["fp16"] and use_cuda,
        bf16=training_config["bf16"] and use_cuda,
        activation_checkpointing=training_config["activation_checkpointing"],
        logging_steps=training_config["logging_steps"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=training_config["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="balanced_accuracy",
        greater_is_better=True,
        dataloader_num_workers=training_config["num_workers"],
        dataloader_pin_memory=use_cuda,
        seed=training_config["seed"],
        data_seed=training_config["seed"],
        remove_unused_columns=False,
        report_to=[],
        run_name=run_dir.name,
    )
    trainer = WeightedLossTrainer(
        class_weights=weights,
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=trainer_metrics(len(config["model"]["labels"])),
        data_collator=multi_view_collate,
        callbacks=[
            LiveMetricsCallback(run_dir, run_metadata),
            FreezeBackboneCallback(training_config["freeze_backbone_epochs"]),
        ],
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    prediction = trainer.predict(validation_dataset)
    logits = np.asarray(prediction.predictions)
    labels = np.asarray(prediction.label_ids)
    metrics, report, matrix, predictions = classification_metrics(
        logits,
        labels,
        len(config["model"]["labels"]),
    )
    metrics.update({key: float(value) for key, value in prediction.metrics.items()})
    metrics.update({"samples": len(validation_dataset), "split": config["data"]["splits"]["validation"]})

    save_evaluation_artifacts(
        run_dir,
        metrics,
        report,
        matrix,
        logits,
        labels,
        predictions,
        validation_dataset.samples,
        config["model"]["labels"],
    )
    write_json(
        run_dir / "run.json",
        {**run_metadata, "metrics": metrics, "training_history": trainer.state.log_history},
    )
    final_model_dir = run_dir / "final_model"
    trainer.save_model(str(final_model_dir))
    model.config.save_pretrained(str(final_model_dir))
    return run_dir, metrics
