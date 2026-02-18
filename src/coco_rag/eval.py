from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from tqdm import tqdm

from coco_rag.config import ensure_dirs, load_config
from coco_rag.data.pipeline import DataModule, load_object_vocabulary
from coco_rag.models.rag_blip import RagBlipCaptioner
from coco_rag.retrieval.engine import RetrievalEngine, retrieval_prompt_from_neighbors
from coco_rag.train import load_experiment_config
from coco_rag.utils.repro import resolve_device, seed_everything

LOGGER = logging.getLogger(__name__)


def _normalize_per_sample_scores(metric: str, raw_scores) -> List[float]:
    normalized: List[float] = []
    for item in list(raw_scores):
        if isinstance(item, (float, int)):
            normalized.append(float(item))
            continue
        if metric == "SPICE" and isinstance(item, dict):
            all_block = item.get("All", {})
            if isinstance(all_block, dict) and "f" in all_block:
                normalized.append(float(all_block["f"]))
                continue
        try:
            normalized.append(float(item))
        except (TypeError, ValueError):
            continue
    return normalized


def _compute_cocoeval_scores(
    refs: Dict[int, List[str]], preds: Dict[int, List[str]]
) -> tuple[Dict[str, float | None], Dict[str, List[float]]]:
    scores: Dict[str, float | None] = {"CIDEr": None, "SPICE": None}
    per_sample: Dict[str, List[float]] = {"CIDEr": [], "SPICE": []}

    try:
        from pycocoevalcap.cider.cider import Cider

        cider, cider_per_sample = Cider().compute_score(refs, preds)
        scores["CIDEr"] = float(cider)
        per_sample["CIDEr"] = _normalize_per_sample_scores(
            "CIDEr", np.asarray(cider_per_sample).tolist()
        )
    except Exception as exc:  # pragma: no cover - dependency/runtime fallback
        LOGGER.warning("CIDEr computation failed: %s", exc)

    try:
        from pycocoevalcap.spice.spice import Spice

        spice, spice_per_sample = Spice().compute_score(refs, preds)
        scores["SPICE"] = float(spice)
        per_sample["SPICE"] = _normalize_per_sample_scores("SPICE", spice_per_sample)
    except Exception as exc:  # pragma: no cover - dependency/runtime fallback
        LOGGER.warning("SPICE computation failed: %s", exc)

    return scores, per_sample


def _compute_bleu_meteor(refs: Dict[int, List[str]], preds: Dict[int, List[str]]) -> Dict[str, float]:
    smooth = SmoothingFunction().method1
    bleu_scores = []
    meteor_scores = []

    for key, pred_list in preds.items():
        pred = pred_list[0]
        references = refs[key]

        ref_tokens = [ref.split() for ref in references]
        pred_tokens = pred.split()

        bleu_scores.append(sentence_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))
        meteor_scores.append(meteor_score([ref.split() for ref in references], pred.split()))

    return {
        "BLEU-4": float(np.mean(bleu_scores) if bleu_scores else 0.0),
        "METEOR": float(np.mean(meteor_scores) if meteor_scores else 0.0),
    }


def _compute_chair(preds: Dict[int, List[str]], gt_objects: Dict[int, Sequence[str]], object_vocab: Sequence[str]) -> Dict[str, float]:
    vocab_set = set(obj.strip().lower() for obj in object_vocab)

    sentence_hallucinations = 0
    total_sentences = 0
    hallucinated_mentions = 0
    total_mentions = 0

    for image_id, pred_list in preds.items():
        caption = pred_list[0].lower()
        tokens = [token.strip(".,;:!?()[]{}\"'") for token in caption.split()]

        mentioned = [tok for tok in tokens if tok in vocab_set]
        gt_set = {obj.strip().lower() for obj in gt_objects.get(image_id, [])}
        hallucinated = [tok for tok in mentioned if tok not in gt_set]

        total_sentences += 1
        if hallucinated:
            sentence_hallucinations += 1

        hallucinated_mentions += len(hallucinated)
        total_mentions += len(mentioned)

    chairs = float(sentence_hallucinations / total_sentences) if total_sentences else 0.0
    chairi = float(hallucinated_mentions / total_mentions) if total_mentions else 0.0
    return {"CHAIRs": chairs, "CHAIRi": chairi}


def _load_checkpoint(model: RagBlipCaptioner, checkpoint_path: Path) -> None:
    payload = torch.load(checkpoint_path, map_location=model.device)
    model.load_state_dict(payload["model_state"], strict=False)


def _build_retrieval_engine(cfg: Dict[str, Any], device: torch.device) -> RetrievalEngine | None:
    retrieval_cfg = cfg.get("retrieval", {})
    if not retrieval_cfg.get("enabled", False) or int(retrieval_cfg.get("k", 0)) <= 0:
        return None

    engine = RetrievalEngine(
        model_name=cfg["models"]["clip_model_name"],
        index_path=Path(retrieval_cfg["index_path"]),
        metadata_path=Path(retrieval_cfg["metadata_path"]),
        embeddings_path=Path(retrieval_cfg["embeddings_path"]),
        device=device,
        normalize=bool(cfg.get("index", {}).get("normalize", True)),
    )
    engine.load()
    return engine


def _batch_retrieval_prompts(retrieval_engine: RetrievalEngine | None, images, k: int) -> List[str]:
    if retrieval_engine is None or k <= 0:
        return [""] * len(images)
    prompts = []
    for image in images:
        neighbors = retrieval_engine.query(image=image, k=k)
        prompts.append(retrieval_prompt_from_neighbors(neighbors))
    return prompts


def evaluate_experiment(cfg: Dict[str, Any], experiment_name: str, split: str = "val") -> Dict[str, Any]:
    exp_cfg = load_experiment_config(cfg, experiment_name)
    run_cfg = exp_cfg["run"]
    eval_cfg = exp_cfg["eval"]
    retrieval_cfg = exp_cfg.get("retrieval", {})

    seed_everything(
        seed=int(run_cfg["seed"]),
        deterministic=bool(run_cfg.get("deterministic", True)),
        cudnn_benchmark=bool(run_cfg.get("cudnn_benchmark", False)),
    )

    device = resolve_device(run_cfg)
    data_module = DataModule(exp_cfg)
    loader = data_module.build_dataloader(split=split, shuffle=False)

    model = RagBlipCaptioner(exp_cfg, device=device)
    ckpt_path = Path(run_cfg["checkpoints_dir"]) / f"{experiment_name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing for {experiment_name}: {ckpt_path}")
    _load_checkpoint(model, ckpt_path)

    retrieval_engine = _build_retrieval_engine(exp_cfg, device=device)

    refs: Dict[int, List[str]] = {}
    preds: Dict[int, List[str]] = {}
    gt_objects: Dict[int, Sequence[str]] = {}
    raw_predictions = []

    warmup_steps = int(eval_cfg.get("latency_warmup_steps", 0))
    latencies_ms: List[float] = []

    model.eval()
    for step, batch in enumerate(tqdm(loader, desc=f"eval[{experiment_name}]"), start=1):
        images = batch["images"]
        ids = batch["image_ids"]
        references = batch["references"]
        objects_batch = batch["objects"]

        retrieval_texts = _batch_retrieval_prompts(
            retrieval_engine=retrieval_engine,
            images=images,
            k=int(retrieval_cfg.get("k", 0)),
        )

        start = time.perf_counter()
        generated = model.generate(
            images=images,
            retrieval_texts=retrieval_texts,
            fusion=str(retrieval_cfg.get("fusion", "gated_cross_attention")),
            max_gen_length=int(eval_cfg["max_gen_length"]),
            num_beams=int(eval_cfg["num_beams"]),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if step > warmup_steps:
            latencies_ms.extend([elapsed_ms / max(1, len(images))] * len(images))

        for image_id, ref_captions, pred_caption, objects, retrieval_text in zip(
            ids, references, generated, objects_batch, retrieval_texts
        ):
            image_id = int(image_id)
            refs[image_id] = list(ref_captions)
            preds[image_id] = [pred_caption]
            gt_objects[image_id] = list(objects)
            raw_predictions.append(
                {
                    "image_id": image_id,
                    "references": list(ref_captions),
                    "prediction": pred_caption,
                    "objects": list(objects),
                    "retrieval_prompt": retrieval_text,
                }
            )

    metric_scores: Dict[str, Any] = {}
    metric_scores.update(_compute_bleu_meteor(refs, preds))
    coco_scores, coco_per_sample = _compute_cocoeval_scores(refs, preds)
    metric_scores.update(coco_scores)

    object_vocab = load_object_vocabulary(exp_cfg)
    metric_scores.update(_compute_chair(preds, gt_objects, object_vocab))
    metric_scores["latency_p95_ms_per_image"] = float(np.percentile(latencies_ms, 95)) if latencies_ms else None

    return {
        "experiment": experiment_name,
        "split": split,
        "checkpoint": str(ckpt_path),
        "metrics": metric_scores,
        "num_samples": len(raw_predictions),
        "predictions": raw_predictions,
        "per_sample_scores": coco_per_sample,
        "config": {
            "retrieval": exp_cfg.get("retrieval", {}),
            "hallucination_penalty": exp_cfg.get("hallucination_penalty", {}),
        },
    }


def eval_main(config_path: str, split: str = "val", experiment: str | None = None) -> Path:
    cfg = load_config(config_path=config_path, experiment_name=None)
    ensure_dirs(cfg)

    if experiment:
        experiments = [experiment]
    else:
        experiments = list(cfg.get("experiments", {}).get("eval_list", []))

    if not experiments:
        raise ValueError("No experiments selected for evaluation")

    evaluations = [evaluate_experiment(cfg, exp, split=split) for exp in experiments]

    output_dir = Path(cfg["run"].get("output_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "results.json"

    payload = {
        "project": cfg.get("project", {}),
        "split": split,
        "evaluations": evaluations,
    }

    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    LOGGER.info("Wrote evaluation results to %s", out_path)
    return out_path
