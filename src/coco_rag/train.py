from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch.optim import AdamW
from tqdm import tqdm

from coco_rag.config import ensure_dirs, load_config
from coco_rag.data.pipeline import DataModule, load_object_vocabulary
from coco_rag.models.rag_blip import RagBlipCaptioner
from coco_rag.retrieval.engine import RetrievalEngine, retrieval_prompt_from_neighbors
from coco_rag.utils.repro import resolve_device, seed_everything

LOGGER = logging.getLogger(__name__)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_experiment_config(base_cfg: Dict[str, Any], experiment: str) -> Dict[str, Any]:
    exp_path = Path("configs") / "experiments" / f"{experiment}.yaml"
    if not exp_path.exists():
        raise FileNotFoundError(f"Missing experiment config: {exp_path}")

    import yaml

    with exp_path.open("r", encoding="utf-8") as handle:
        override = yaml.safe_load(handle) or {}
    cfg = _deep_merge(base_cfg, override)
    cfg["name"] = experiment
    return cfg


def _build_forbidden_token_lookup(model: RagBlipCaptioner, object_vocab: Sequence[str]) -> Dict[str, int]:
    lookup: Dict[str, int] = {}
    for obj in object_vocab:
        token_ids = model.processor.tokenizer(
            obj, add_special_tokens=False, return_attention_mask=False
        )["input_ids"]
        if token_ids:
            lookup[obj] = int(token_ids[0])
    return lookup


def _forbidden_ids_for_batch(
    object_batch: Sequence[Sequence[str]],
    object_vocab: Sequence[str],
    token_lookup: Dict[str, int],
) -> List[List[int]]:
    vocab_set = set(object_vocab)
    batch_forbidden: List[List[int]] = []

    for objects in object_batch:
        allowed = {obj.strip().lower() for obj in objects if obj.strip()}
        forbidden = vocab_set - allowed
        ids = [token_lookup[obj] for obj in forbidden if obj in token_lookup]
        batch_forbidden.append(ids)

    return batch_forbidden


def _build_retrieval_engine_if_needed(cfg: Dict[str, Any], data_module: DataModule, train_dataset):
    retrieval_cfg = cfg.get("retrieval", {})
    enabled = bool(retrieval_cfg.get("enabled", False)) and int(retrieval_cfg.get("k", 0)) > 0
    if not enabled:
        return None

    run_cfg = cfg["run"]
    device = resolve_device(run_cfg)

    engine = RetrievalEngine(
        model_name=cfg["models"]["clip_model_name"],
        index_path=Path(retrieval_cfg["index_path"]),
        metadata_path=Path(retrieval_cfg["metadata_path"]),
        embeddings_path=Path(retrieval_cfg["embeddings_path"]),
        device=device,
        normalize=bool(cfg.get("index", {}).get("normalize", True)),
    )

    if Path(retrieval_cfg["index_path"]).exists() and Path(retrieval_cfg["metadata_path"]).exists():
        engine.load()
        return engine

    image_loader = data_module.image_loader_for_dataset(train_dataset)
    engine.build(
        samples=list(train_dataset),
        image_loader=image_loader,
        batch_size=int(cfg.get("index", {}).get("batch_size", 32)),
    )
    return engine


def _batch_retrieval_prompts(retrieval_engine: RetrievalEngine | None, images, k: int) -> List[str]:
    if retrieval_engine is None or k <= 0:
        return [""] * len(images)

    prompts = []
    for image in images:
        neighbors = retrieval_engine.query(image=image, k=k)
        prompts.append(retrieval_prompt_from_neighbors(neighbors))
    return prompts


def train_one_experiment(cfg: Dict[str, Any], experiment_name: str) -> Path:
    exp_cfg = load_experiment_config(cfg, experiment_name)
    run_cfg = exp_cfg["run"]
    train_cfg = exp_cfg["train"]
    retrieval_cfg = exp_cfg.get("retrieval", {})

    seed_everything(
        seed=int(run_cfg["seed"]),
        deterministic=bool(run_cfg.get("deterministic", True)),
        cudnn_benchmark=bool(run_cfg.get("cudnn_benchmark", False)),
    )

    device = resolve_device(run_cfg)
    LOGGER.info("Training experiment=%s on device=%s", experiment_name, device)

    data_module = DataModule(exp_cfg)
    train_loader = data_module.build_dataloader(split="train", shuffle=True)

    model = RagBlipCaptioner(exp_cfg, device=device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    object_vocab = load_object_vocabulary(exp_cfg)
    token_lookup = _build_forbidden_token_lookup(model, object_vocab)

    train_dataset = train_loader.dataset
    retrieval_engine = _build_retrieval_engine_if_needed(exp_cfg, data_module, train_dataset)

    model.train()
    epochs = int(train_cfg["epochs"])
    log_every = int(train_cfg.get("log_every_steps", 20))

    global_step = 0
    for epoch in range(1, epochs + 1):
        progress = tqdm(train_loader, desc=f"train[{experiment_name}] epoch={epoch}")
        running_loss = 0.0

        for batch in progress:
            images = batch["images"]
            captions = batch["captions"]
            object_batch = batch["objects"]

            retrieval_texts = _batch_retrieval_prompts(
                retrieval_engine=retrieval_engine,
                images=images,
                k=int(retrieval_cfg.get("k", 0)),
            )

            forbidden_ids = _forbidden_ids_for_batch(object_batch, object_vocab, token_lookup)

            output = model(
                images=images,
                captions=captions,
                retrieval_texts=retrieval_texts,
                max_target_length=int(train_cfg["max_target_length"]),
                fusion=str(retrieval_cfg.get("fusion", "gated_cross_attention")),
                hallucination_forbidden_token_ids=forbidden_ids,
            )

            loss = output.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(train_cfg["grad_clip_norm"]))
            optimizer.step()

            running_loss += float(loss.item())
            global_step += 1
            if global_step % log_every == 0:
                progress.set_postfix(loss=f"{running_loss / log_every:.4f}")
                running_loss = 0.0

    checkpoint_dir = Path(run_cfg["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{experiment_name}.pt"

    payload = {
        "experiment": experiment_name,
        "config": exp_cfg,
        "model_state": model.state_dict(),
    }
    torch.save(payload, ckpt_path)
    LOGGER.info("Saved checkpoint to %s", ckpt_path)
    return ckpt_path


def train_main(config_path: str, experiment: str | None = None, train_all_eval_list: bool = False) -> None:
    cfg = load_config(config_path=config_path, experiment_name=None)
    ensure_dirs(cfg)

    if train_all_eval_list:
        experiments = list(cfg.get("experiments", {}).get("eval_list", []))
    elif experiment:
        experiments = [experiment]
    else:
        experiments = [cfg.get("experiments", {}).get("default_train", "baseline")]

    if not experiments:
        raise ValueError("No experiments selected for training")

    trained = []
    for exp in experiments:
        ckpt = train_one_experiment(cfg, exp)
        trained.append(str(ckpt))

    manifest = Path(cfg["run"].get("output_dir", "artifacts")) / "trained_checkpoints.json"
    with manifest.open("w", encoding="utf-8") as handle:
        json.dump({"checkpoints": trained}, handle, indent=2)

    LOGGER.info("Training complete for experiments: %s", ", ".join(experiments))
