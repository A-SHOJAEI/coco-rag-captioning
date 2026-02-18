from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import faiss
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from coco_rag.data.datasets import CaptionSample

LOGGER = logging.getLogger(__name__)


@dataclass
class RetrievalRecord:
    image_id: int
    caption: str
    objects: List[str]


class RetrievalEngine:
    def __init__(
        self,
        model_name: str,
        index_path: Path,
        metadata_path: Path,
        embeddings_path: Path,
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embeddings_path = embeddings_path
        self.device = device
        self.normalize = normalize

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.model.eval()

        self.index: faiss.Index | None = None
        self.metadata: List[RetrievalRecord] = []

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image], batch_size: int) -> np.ndarray:
        outputs: List[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            encoded = self.processor(images=list(batch), return_tensors="pt")
            pixel_values = encoded["pixel_values"].to(self.device)
            image_features = self.model.get_image_features(pixel_values=pixel_values)
            feats = image_features.detach().cpu().numpy().astype(np.float32)
            if self.normalize:
                norms = np.linalg.norm(feats, axis=1, keepdims=True)
                feats = feats / np.clip(norms, a_min=1e-12, a_max=None)
            outputs.append(feats)
        return np.vstack(outputs)

    def build(
        self,
        samples: Sequence[CaptionSample],
        image_loader: Callable[[CaptionSample], Image.Image],
        batch_size: int,
    ) -> None:
        records = [
            RetrievalRecord(image_id=s.image_id, caption=s.caption, objects=list(s.objects)) for s in samples
        ]
        images = [image_loader(sample) for sample in tqdm(samples, desc="Loading images for retrieval")]
        embeddings = self.encode_images(images, batch_size=batch_size)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index = index
        self.metadata = records

        self._save(embeddings)
        LOGGER.info("Built retrieval index: vectors=%d dim=%d", index.ntotal, dim)

    def _save(self, embeddings: np.ndarray) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))

        with self.metadata_path.open("w", encoding="utf-8") as handle:
            json.dump([asdict(item) for item in self.metadata], handle, indent=2)

        np.save(self.embeddings_path, embeddings)

    def load(self) -> None:
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                "Retrieval artifacts missing. Run data/index prep first. "
                f"Expected {self.index_path} and {self.metadata_path}."
            )
        self.index = faiss.read_index(str(self.index_path))
        with self.metadata_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.metadata = [RetrievalRecord(**item) for item in payload]
        LOGGER.info("Loaded retrieval index with %d vectors", self.index.ntotal)

    @torch.no_grad()
    def query(self, image: Image.Image, k: int) -> List[RetrievalRecord]:
        if k <= 0:
            return []
        if self.index is None:
            self.load()

        encoded = self.processor(images=[image], return_tensors="pt")
        pixel_values = encoded["pixel_values"].to(self.device)
        query_vec = self.model.get_image_features(pixel_values=pixel_values).detach().cpu().numpy().astype(np.float32)
        if self.normalize:
            query_vec = query_vec / np.clip(np.linalg.norm(query_vec, axis=1, keepdims=True), 1e-12, None)

        k_eff = min(k, len(self.metadata))
        _, indices = self.index.search(query_vec, k_eff)
        return [self.metadata[int(i)] for i in indices[0] if int(i) >= 0]


def retrieval_prompt_from_neighbors(neighbors: Sequence[RetrievalRecord], max_objects: int = 20) -> str:
    if not neighbors:
        return ""

    seen = set()
    ordered_objects: List[str] = []
    for n in neighbors:
        for obj in n.objects:
            token = obj.strip().lower()
            if token and token not in seen:
                seen.add(token)
                ordered_objects.append(token)
            if len(ordered_objects) >= max_objects:
                break
        if len(ordered_objects) >= max_objects:
            break

    if not ordered_objects:
        return ""
    return "retrieved objects: " + ", ".join(ordered_objects)
