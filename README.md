***English** | [Français](README.fr.md)*

# TRNTR-GTEX

**A small open encoder for H&E histology.** TRNTR-S384-GTEX v1.3 is a ViT-S/14 (22 million parameters, 384 dimensions)
distilled from **H-optimus-0** (Bioptimus, 1.1 billion parameters) on 1,753 public GTEx slides. It was trained on public
data only, on one GPU at a time, and it encodes about 38 times faster than its teacher on a CPU,
and 31 times on an RTX 3090.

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
| Patches per second, 12-core CPU | 38 | 38 | 1.0 | 12 | 38 |
| Patches per second, RTX 3090 (float16) | 2,830 | 2,830 | 91 | 991 | 2,830 |

\* One run; its token targets were projected on other principal components.

Patches per second: encoder only, without slide reading or tile decoding.

**The published weights are the first run (bold).** The second run scored slightly higher on every line.

- **Strengths:** cheap to run, stable when the patch is rotated or mirrored, and good at naming tissue when image colours
  have been processed differently.
- **Main weakness: a change of scanner.** On 23 tissue cores never used in training, the same tile scanned on another scanner is
  among the 10 closest in 66% of cases (69% for the second run), against 84% for DINOv2-S, 77% for the teacher and 86% for H0-mini. Under another
  staining it does as well as DINOv2-S (31% for both; teacher 35%). To match tiles across scanners, use one of the others, or keep the
  speed of TRNTR-GTEX and add a small head (next section).
- **Colour transfer mostly helps with the scanner:** one extra epoch with it raised that figure from 47% to 68%, against 24% to
  30% for another staining.
- **The colorectal test is a test of colour robustness.** The probe learned on raw colours (NCT-CRC-HE-100K-NONORM) and was
  tested on other patients whose patches had been colour-normalised (CRC-VAL-HE-7K). Slides of both sets come in part from the same
  biobank, so it says nothing about transfer to another hospital.
- **Training tissue is adult, non-tumour and post-mortem** (40 tissue sites). It is not equivalent to normal surgical histology: of
  the 1,207 training slides with a known autolysis score (out of 1,753), 14% show none, 52% mild, 25% moderate and 9% severe autolysis.
  Tumours were never shown to the student.

## A small head for several scanners

Scan **one slide** on each of your scanners, align the scans, and fit this linear layer. It maps each tile to the mean of its views;
the encoder does not change, and the extra cost is one 384 × 384 matrix product.

```python
import numpy as np

def scanner_head(V, lam=0.1):         # V: (scanners, tiles, 384), `cls` of the same tiles on each scanner
    X, Y = V.reshape(-1, V.shape[-1]), np.tile(V.mean(0), (len(V), 1))
    m, s = X.mean(0), X.std(0)
    Z, T = (X - m) / s, (Y - m) / s
    W = np.linalg.solve(Z.T @ Z / len(Z) + lam * np.eye(Z.shape[1]), Z.T @ T / len(Z))
    return lambda cls: (cls - m) / s @ W
```

| Same tile on another scanner, among the 10 closest | Published weights | Second run |
|---|---|---|
| No head | 66% | 69% |
| No head, slide mean removed (no paired scan needed) | 78% | 81% |
| Head learned from one slide (median of 13 slides, one per staining; range) | 83% (80–86%) | 86% (84–87%) |
| Head learned from all 13 slides | 86% | 88% |

- **Test:** the head learned on 23 cores of the PLISM tissue microarray and was judged on the 23 others. In each pair of scans, one of the
  two scanners was new to the head.
- **Slide mean removed:** subtract from each `cls` the mean `cls` of its slide. The effect on tissue naming was not measured for this model.
- **Cost on the other tests** (head from 13 slides): at most 0.014 lost on the colorectal, PCam and rotation tests. The colorectal and
  PCam tests use a linear classifier, which is almost blind to a linear head, so they say little here. Not measured for the head from one
  slide.
- **Limits:** one microarray, at ×20 only, and a microarray slide holds many tissues. A slide with a single tissue may do less well.
- **Learn the head on your own slides.** Do not assume that a head learned on PLISM transfers; it helped slightly on canine slides from
  five scanners.
- The larger encoders also gain from the head from 13 slides: 97% for H0-mini, 95% for the teacher, 91% for DINOv2-S.

## How it was trained

- **Teacher targets,** computed once: H-optimus-0 class token, mean of the patch tokens, and maps of patch tokens (8×8, and
  16×16 at ×20), projected on principal components fitted
  on GTEx training slides.
- **Student:** DINOv2-S, fully fine-tuned for 3 epochs on 8.66 million patches; four linear heads, dropped after training;
  the loss is the sum of (1 − cosine similarity).
- **Colour:** half of the patches are recoloured with the palette of another slide, using
  [CHROMA](https://github.com/RemiMathevet/ChromaV2). Palettes come from the GTEx training slides and from 1,150 TCGA slides
  (a few numbers per slide; no TCGA image was used).
- **Orientation:** patches are rotated or mirrored at random, while the target stays the teacher's output on the upright patch.
- **Cost:** about 12 h for the teacher targets on one A100, and 20 h for each training run on one L4 (Google Colab).

81 donors were held out from training. A manuscript describing the method and all benchmarks is in preparation.

## In progress

**GTEx + TCGA version.** Same recipe as v1.3, but half of the GTEx slides are replaced with TCGA tumour slides
(876 TCGA and 877 GTEx slides, all public). It is being computed now.

It will be released only if it detects lymph-node metastases better than v1.3, by a criterion set before training.
A short trial has already shown a trade-off: it follows its teacher slightly less closely on GTEx tissue.

## Licence and credits

Apache 2.0. Architecture and initial weights: DINOv2 (Meta AI, Apache 2.0). Distilled from H-optimus-0 (Bioptimus, Apache
2.0); this project is not affiliated with or endorsed by Bioptimus. Training images: GTEx (CC BY 4.0); we acknowledge the
GTEx Consortium. See `NOTICE`.

Code and documentation were written with Claude (Anthropic) under the direction of Rémi Mathevet.
