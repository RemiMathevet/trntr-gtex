***English** | [Français](README.fr.md)*

# NAViT: Not Another Vision Transformer

*Home of the TRNTR-GTEX encoder. Not related to [NaViT](https://arxiv.org/abs/2307.06304) (Google DeepMind), a vision transformer for
native image resolutions.*

**A small open encoder for H&E histology.** TRNTR-S384-GTEX v1.3 is a ViT-S/14 (22 million parameters, 384 dimensions)
distilled from **H-optimus-0** (Bioptimus, 1.1 billion parameters) on 1,753 public GTEx slides. It was trained on public
data only, on one GPU at a time, and it encodes about 38 times faster than its teacher on a CPU.

**Status: research weights.** Not a medical device, not validated for diagnosis.

## Use it

```bash
pip install -r requirements.txt
python load.py          # loads the model and checks its output
```

```python
from load import load, embed
model = load()                        # GPU if available, otherwise CPU
cls, tokens = embed(model, patches)   # patches: uint8 RGB (N, 224, 224, 3)
                                      # cls (N, 384), tokens (N, 16, 16, 384)
```

- **Resolution:** read 224 px patches at 0.5, 1 or 2 µm/px (×20, ×10, ×5), the three scales seen in training.
- **Colour:** give native colours; the training did not use colour normalisation.
- **Which vector:** use `cls` to compare patches, and the average of the `tokens` inside an object to describe that object.
- The first call downloads the DINOv2 code (not its weights) through `torch.hub`.

## What it does well, and what it does not

| | TRNTR-GTEX v1.3 (two runs) | Same recipe, no colour transfer* | H-optimus-0 (teacher) | H0-mini | DINOv2-S (starting point) |
|---|---|---|---|---|---|
| Parameters | 22 M | 22 M | 1.1 B | 86 M | 22 M |
| Colorectal tissue, 9 classes (balanced accuracy) | **0.919** / 0.926 | 0.725 | 0.880 | 0.816 | 0.753 |
| Lymph-node metastasis, PCam (AUC) | **0.957** / 0.962 | 0.942 | 0.982 | 0.981 | 0.932 |
| Same tile under another stain or scanner, plismbench (mean top-10) | **0.356** / 0.370 | 0.232 | 0.413 | 0.455 | 0.436 |
| 10 nearest neighbours kept under rotation, ×20 | **0.931** / 0.933 | 0.934 | 0.850 | 0.862 | 0.544 |
| Patches per second, 12-core CPU | 38 | 38 | 1.0 | 12 | not measured |

\* One run, trained with the earlier projection of the token targets (see below).

**The published weights are the first run (bold),** as for version 1.2. The second run scored slightly higher on every line.

- **Strengths:** cheap to run, stable when the patch is rotated or mirrored, and good at naming tissue when image colours
  have been processed differently.
- **Main weakness: a change of scanner.** On 23 tissue cores never used in training, the same tile scanned on another scanner is
  among the 10 closest in 66% of cases (69% for the second run), against 84% for DINOv2-S, 77% for the teacher and 86% for H0-mini. Under another
  staining it does as well as DINOv2-S (31% for both; teacher 35%). To match tiles across scanners, use one of the others.
- **Colour transfer mostly helps with the scanner:** one extra epoch with it raised that figure from 47% to 68%, against 24% to
  30% for another staining.
- **The colorectal test is a test of colour robustness.** The probe learned on raw colours (NCT-CRC-HE-100K-NONORM) and was
  tested on other patients whose patches had been colour-normalised (CRC-VAL-HE-7K). Slides of both sets come in part from the same
  biobank, so it says nothing about transfer to another hospital.
- **Training tissue is normal and adult** (40 tissue sites, post-mortem). Tumours were never shown to the student.

## How it was trained

- **Teacher targets,** computed once: H-optimus-0 class token, mean of the patch tokens, and maps of patch tokens (8×8, and
  16×16 at ×20), projected on principal components.
- **What changed from version 1.2:** this projection, now fitted on GTEx training slides alone. The token targets are also stored in
  8 bits, and other GPUs were used. The scores stay at the same level.
- **Student:** DINOv2-S, fully fine-tuned for 3 epochs on 8.66 million patches; four linear heads, dropped after training;
  the loss is the sum of (1 − cosine similarity).
- **Colour:** half of the patches are recoloured with the palette of another slide, using
  [CHROMA](https://github.com/RemiMathevet/ChromaV2). Palettes come from the GTEx training slides and from 1,150 TCGA slides
  (a few numbers per slide; no TCGA image was used).
- **Orientation:** patches are rotated or mirrored at random, while the target stays the teacher's output on the upright patch.
- **Cost:** about 12 h for the teacher targets on one A100, and 20 h for each training run on one L4 (Google Colab).

81 donors were held out from training. A manuscript describing the method and all benchmarks is in preparation.

## Licence and credits

Apache 2.0. Architecture and initial weights: DINOv2 (Meta AI, Apache 2.0). Distilled from H-optimus-0 (Bioptimus, Apache
2.0); this project is not affiliated with or endorsed by Bioptimus. Training images: GTEx (CC BY 4.0); we acknowledge the
GTEx Consortium. See `NOTICE`.

Code and documentation were written with Claude (Anthropic) under the direction of Rémi Mathevet.
