# coco-rag-captioning

RAG-augmented image captioning with BLIP and LoRA on COCO. Here's how to run it.

## Architecture

This project implements retrieval-augmented image captioning on MS COCO 2017. The pipeline combines:

- **Caption model**: `Salesforce/blip-image-captioning-base` via `BlipForConditionalGeneration`.
- **Parameter-efficient fine-tuning**: LoRA adapters on the BLIP text decoder (`q_proj`, `v_proj`).
- **Retrieval**: CLIP image embeddings (`openai/clip-vit-large-patch14`) indexed with FAISS `IndexFlatIP`. At inference time, the top-k nearest training images provide grounding context.
- **Retrieval-to-caption fusion**:
  - `gated_cross_attention` -- adds a projected retrieval vector to encoder hidden states with a learned gate.
  - `prefix` -- prepends retrieval prefix tokens to encoder hidden states.
- **Hallucination penalty**: an auxiliary loss term that penalises probability mass on object tokens absent from the ground-truth annotations.
- **Evaluation**: BLEU-4, METEOR, CIDEr, SPICE, CHAIRs, CHAIRi, and p95 latency per image.

## Baselines and Ablations

Five experiment configs are provided in `configs/experiments/`:

| Experiment | Retrieval | k | Fusion | Hallucination penalty |
|---|:---:|:---:|---|:---:|
| `baseline` | off | 0 | gated_cross_attention | on (0.05) |
| `ablation_retrieval_k5` | on | 5 | gated_cross_attention | on (0.05) |
| `ablation_retrieval_k20` | on | 20 | gated_cross_attention | on (0.05) |
| `ablation_fusion_prefix` | on | 5 | prefix | on (0.05) |
| `ablation_no_hallucination_penalty` | on | 5 | gated_cross_attention | off |

## Getting Started

### Prerequisites

- Python 3.10+
- A CUDA-capable GPU is strongly recommended for training and evaluation.

### 1. Set up the environment

```bash
make setup
```

This creates a virtual environment and installs all dependencies from `requirements.txt` and `pyproject.toml`.

### 2. Obtain COCO 2017 data

The default config (`configs/default.yaml`) is set to automatically download the COCO 2017 train/val images and annotations from `images.cocodataset.org`. Alternatively, you can place the data manually:

```
data/coco/
  train2017/
  val2017/
  annotations/
    captions_train2017.json
    instances_train2017.json
    instances_val2017.json
```

### 3. Run the full pipeline

```bash
make all CONFIG=configs/default.yaml SPLIT=val
```

This will:
1. Download and prepare COCO data (if not already present).
2. Build the FAISS retrieval index from CLIP embeddings of the training set.
3. Train the LoRA-adapted BLIP model for each experiment.
4. Evaluate all experiments and write results to `artifacts/`.

Expected outputs:
- `artifacts/results.json` -- per-sample predictions and aggregate metrics.
- `artifacts/report.md` -- formatted results table.
- `checkpoints/*.pt` -- trained model checkpoints.

## Configuration

All pipeline behaviour is controlled through YAML config files in `configs/`.

- **`configs/default.yaml`** -- Full COCO pipeline with `Salesforce/blip-image-captioning-base`, LoRA rank 16, 5 training epochs, beam search with 3 beams, and hallucination penalty enabled.
- **`configs/experiments/*.yaml`** -- Per-experiment overrides for retrieval depth, fusion strategy, and hallucination penalty.

Key configuration sections:

| Section | Controls |
|---|---|
| `models` | BLIP and CLIP model names, LoRA hyperparameters |
| `retrieval` | Enable/disable retrieval, k, fusion method, index paths |
| `hallucination_penalty` | Enable/disable and loss weight |
| `data` | Dataset kind, COCO paths, download settings |
| `train` | Batch size, epochs, learning rate, gradient clipping |
| `eval` | Generation length, beam count, bootstrap samples |

Refer to `configs/default.yaml` for the full specification.

## Project Structure

```
configs/                 # YAML configuration files
  default.yaml           # Full COCO config
  experiments/           # Per-experiment overrides
scripts/
  setup_venv.sh          # Environment setup script
src/coco_rag/
  cli.py                 # Command-line entry point
  config.py              # Config loading and validation
  eval.py                # Evaluation metrics (BLEU, CIDEr, CHAIR, etc.)
  report.py              # Results formatting
  train.py               # Training loop with LoRA
  models/
    rag_blip.py          # RAG-augmented BLIP captioner
  retrieval/
    engine.py            # CLIP + FAISS retrieval engine
  utils/
    logging.py           # Logging utilities
    repro.py             # Seed and determinism controls
```

## Reproducibility

Determinism is enforced via `seed_everything` and seeded DataLoader workers in `src/coco_rag/utils/repro.py`. Set `run.seed` in the config to control the global seed.

## License

See repository settings for license information.
