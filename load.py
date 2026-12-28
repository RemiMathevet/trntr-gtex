"""TRNTR-S384-GTEX v1.3: DINOv2 ViT-S/14 distilled from H-optimus-0 on public GTEx slides (H&E).

    from load import load, embed
    model = load()                       # dinov2_vits14 architecture + TRNTR-GTEX weights
    cls, tokens = embed(model, patches)  # patches: uint8 RGB (N, 224, 224, 3), read at 0.5, 1 or 2 µm/px
                                         # cls (N, 384), tokens (N, 16, 16, 384)

`python load.py` loads the model and checks its output on a fixed input.
"""
from pathlib import Path

import numpy as np
import torch

WEIGHTS = Path(__file__).with_name("trntr_s384_gtex_v1.3.safetensors")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)        # ImageNet normalisation, as DINOv2


def load(weights=WEIGHTS, device=None):
    from safetensors.torch import load_file
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False)
    model.load_state_dict({k: v.float() for k, v in load_file(str(weights)).items()})
    return model.to(device).eval()


@torch.inference_mode()
def embed(model, patches, batch=64):
    """uint8 RGB (N, 224, 224, 3) -> CLS (N, 384) and patch tokens (N, 16, 16, 384), as numpy float32."""
    dev = next(model.parameters()).device
    m, s = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1), torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    C, T = [], []
    for i in range(0, len(patches), batch):
        x = torch.from_numpy(np.array(patches[i:i + batch])).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            o = model.forward_features((x - m) / s)
        C.append(o["x_norm_clstoken"].float().cpu().numpy())
        T.append(o["x_norm_patchtokens"].float().reshape(len(x), 16, 16, -1).cpu().numpy())
    return np.concatenate(C), np.concatenate(T)


if __name__ == "__main__":
    ramp = np.linspace(60, 230, 224).astype(np.uint8)
    x = np.stack([np.broadcast_to(ramp[:, None], (224, 224)), np.broadcast_to(ramp, (224, 224)), np.full((224, 224), 170, np.uint8)], -1)[None]
    cls, tok = embed(load(), x)
    assert cls.shape == (1, 384) and tok.shape == (1, 16, 16, 384), (cls.shape, tok.shape)
    ref = np.array([0.713, 4.157, -2.258, 2.094, -0.864, -1.918], np.float32)
    assert np.abs(cls[0, :6] - ref).max() < 0.05, f"unexpected output: {cls[0, :6]} instead of {ref}"
    print("TRNTR-S384-GTEX v1.3 OK", cls.shape, tok.shape)
