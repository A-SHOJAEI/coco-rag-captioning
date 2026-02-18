from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import BlipForConditionalGeneration, BlipProcessor

LOGGER = logging.getLogger(__name__)


@dataclass
class ForwardOutput:
    loss: torch.Tensor
    logits: torch.Tensor


class RagBlipCaptioner(nn.Module):
    def __init__(self, cfg: Dict, device: torch.device) -> None:
        super().__init__()
        model_name = cfg["models"]["blip_model_name"]

        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)
        self.device = device

        self.hidden_size = int(self.model.config.text_config.hidden_size)
        self.retrieval_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.retrieval_gate = nn.Parameter(torch.tensor(0.0))

        self.hallucination_weight = float(cfg.get("hallucination_penalty", {}).get("weight", 0.0))
        self.hallucination_enabled = bool(cfg.get("hallucination_penalty", {}).get("enabled", False))

        lora_cfg = cfg["models"].get("lora", {})
        if lora_cfg.get("enabled", True):
            self._apply_lora(lora_cfg)

        self.to(device)

    def _apply_lora(self, lora_cfg: Dict) -> None:
        target_modules = list(lora_cfg.get("target_modules", ["q_proj", "v_proj"]))
        config = LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            target_modules=target_modules,
            lora_dropout=float(lora_cfg.get("dropout", 0.1)),
            bias="none",
            task_type="CAUSAL_LM",
        )

        try:
            self.model.text_decoder = get_peft_model(self.model.text_decoder, config)
            LOGGER.info("Applied LoRA to BLIP text decoder with target modules: %s", target_modules)
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.warning("LoRA application failed, continuing without LoRA: %s", exc)

    def _tokenize_captions(self, captions: Sequence[str], max_length: int) -> torch.Tensor:
        tokenized = self.processor.tokenizer(
            list(captions),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        labels = tokenized["input_ids"]
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return labels.to(self.device)

    def _shift_right(self, labels: torch.Tensor) -> torch.Tensor:
        pad_token_id = self.processor.tokenizer.pad_token_id
        bos_token_id = self.processor.tokenizer.bos_token_id
        if bos_token_id is None:
            bos_token_id = self.processor.tokenizer.cls_token_id

        decoder_input_ids = labels.clone()
        decoder_input_ids[decoder_input_ids == -100] = pad_token_id
        decoder_input_ids = torch.cat(
            [
                torch.full(
                    (decoder_input_ids.size(0), 1),
                    bos_token_id,
                    dtype=decoder_input_ids.dtype,
                    device=decoder_input_ids.device,
                ),
                decoder_input_ids[:, :-1],
            ],
            dim=1,
        )
        return decoder_input_ids

    def _encode_retrieval_texts(self, retrieval_texts: Sequence[str]) -> torch.Tensor:
        if not retrieval_texts:
            return torch.zeros((0, self.hidden_size), device=self.device)

        tok = self.processor.tokenizer(
            list(retrieval_texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=32,
        )
        input_ids = tok["input_ids"].to(self.device)
        attention_mask = tok["attention_mask"].to(self.device)

        embed_tokens = self.model.text_decoder.get_input_embeddings()
        token_embeds = embed_tokens(input_ids)

        mask = attention_mask.unsqueeze(-1)
        pooled = (token_embeds * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1)
        return pooled

    def _augment_encoder_states(
        self,
        encoder_states: torch.Tensor,
        retrieval_texts: Sequence[str],
        fusion: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = encoder_states.size(0)
        encoder_mask = torch.ones(
            encoder_states.size()[:-1], dtype=torch.long, device=encoder_states.device
        )

        if not retrieval_texts or all(not t.strip() for t in retrieval_texts):
            return encoder_states, encoder_mask

        retrieval_vec = self._encode_retrieval_texts(retrieval_texts)
        projected = self.retrieval_proj(retrieval_vec)

        if fusion == "prefix":
            prefix_len = 4
            prefix_tokens = projected.unsqueeze(1).repeat(1, prefix_len, 1)
            encoder_states = torch.cat([prefix_tokens, encoder_states], dim=1)
            prefix_mask = torch.ones((batch, prefix_len), dtype=torch.long, device=encoder_states.device)
            encoder_mask = torch.cat([prefix_mask, encoder_mask], dim=1)
            return encoder_states, encoder_mask

        gate = torch.sigmoid(self.retrieval_gate)
        encoder_states = encoder_states + gate * projected.unsqueeze(1)
        return encoder_states, encoder_mask

    def forward(
        self,
        images,
        captions: Sequence[str],
        retrieval_texts: Sequence[str],
        max_target_length: int,
        fusion: str,
        hallucination_forbidden_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> ForwardOutput:
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)

        vision_outputs = self.model.vision_model(pixel_values=pixels, return_dict=True)
        encoder_states = vision_outputs.last_hidden_state
        encoder_states, encoder_mask = self._augment_encoder_states(
            encoder_states=encoder_states,
            retrieval_texts=retrieval_texts,
            fusion=fusion,
        )

        labels = self._tokenize_captions(captions, max_length=max_target_length)
        decoder_input_ids = self._shift_right(labels)
        decoder_attention_mask = (decoder_input_ids != self.processor.tokenizer.pad_token_id).long()

        outputs = self.model.text_decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_states,
            encoder_attention_mask=encoder_mask,
            labels=labels,
            return_dict=True,
        )

        loss = outputs.loss
        logits = outputs.logits

        if self.hallucination_enabled and self.hallucination_weight > 0 and hallucination_forbidden_token_ids:
            penalty = self._hallucination_penalty(logits, hallucination_forbidden_token_ids)
            loss = loss + self.hallucination_weight * penalty

        return ForwardOutput(loss=loss, logits=logits)

    def _hallucination_penalty(
        self,
        logits: torch.Tensor,
        forbidden_ids_batch: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        penalties = []
        for i, forbidden_ids in enumerate(forbidden_ids_batch):
            if not forbidden_ids:
                penalties.append(torch.zeros((), device=logits.device))
                continue
            ids = torch.tensor(forbidden_ids, dtype=torch.long, device=logits.device)
            penalties.append(probs[i].index_select(dim=-1, index=ids).mean())
        return torch.stack(penalties).mean()

    @torch.no_grad()
    def generate(
        self,
        images,
        retrieval_texts: Sequence[str],
        fusion: str,
        max_gen_length: int,
        num_beams: int,
    ) -> List[str]:
        self.eval()
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)
        vision_outputs = self.model.vision_model(pixel_values=pixels, return_dict=True)
        encoder_states = vision_outputs.last_hidden_state
        encoder_states, encoder_mask = self._augment_encoder_states(
            encoder_states=encoder_states,
            retrieval_texts=retrieval_texts,
            fusion=fusion,
        )

        bos_token_id = self.processor.tokenizer.bos_token_id
        if bos_token_id is None:
            bos_token_id = self.processor.tokenizer.cls_token_id
        decoder_input_ids = torch.full(
            (encoder_states.size(0), 1),
            bos_token_id,
            dtype=torch.long,
            device=self.device,
        )

        generated_ids = self.model.text_decoder.generate(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_states,
            encoder_attention_mask=encoder_mask,
            max_length=max_gen_length,
            num_beams=num_beams,
            do_sample=False,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )

        captions = self.processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return [caption.strip() for caption in captions]
