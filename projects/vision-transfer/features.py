"""Apply a shared 224 px crop, then normalize for each pretrained backbone."""
import hashlib
import json

import numpy as np
import torch
from PIL import Image
from torch import nn

from prepare import LABELS, STUDY, inventory


def read_views(data, split, family):
    raw = (data / "cases.json").read_bytes()
    rows = json.loads(raw)
    if [{k: v for k, v in r.items() if k != "sha256"} for r in rows] != inventory():
        raise ValueError("unexpected label, ID or split")
    rows = [r for r in rows if r["split"] == split]
    views = []
    for row in rows:
        path = data / (row["id"] + ".png")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("image has changed")
        with Image.open(path) as im:
            views.append(np.array(im.crop((16, 16, 240, 240))))
    x = torch.tensor(np.stack(views)).permute(0, 3, 1, 2).float() / 255
    mean, std = (([0.5] * 3, [0.5] * 3) if family == "vit" else
                 ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    x = (x - torch.tensor(mean)[None, :, None, None]) / torch.tensor(std)[None, :, None, None]
    return rows, x, torch.tensor([LABELS.index(r["label"]) for r in rows]), hashlib.sha256(raw).hexdigest()


class Classifier(nn.Module):
    def __init__(self, family, tune):
        super().__init__()
        self.family = family
        name, rev = STUDY["models"][family]
        if family == "mobile":
            from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
            self.backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights[rev])
            width = self.backbone.classifier[0].in_features
            self.backbone.classifier = nn.Identity()
        else:
            from transformers import AutoModel
            extra = {"add_pooling_layer": False} if family == "vit" else {}
            self.backbone = AutoModel.from_pretrained(name, revision=rev, use_safetensors=True,
                                                      trust_remote_code=False, **extra)
            width = self.backbone.config.hidden_size
        self.backbone.requires_grad_(tune)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(LABELS)))

    def forward(self, x):
        features = self.backbone(x)
        if self.family != "mobile":
            features = features.last_hidden_state[:, 0]
        return self.head(features)
