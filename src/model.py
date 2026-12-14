"""The classifier: a pretrained timm backbone with a new 7-output head."""
import timm
from torch import nn

from src.config import CLASSES


def build_model(name="efficientnet_b0", num_classes=len(CLASSES), pretrained=True, drop_rate=0.2):
    """`pretrained=True` downloads ImageNet weights; use False when loading your own checkpoint."""
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)
    # timm starts EfficientNet's new head with large weights, so the untrained model is very
    # confident and wrong (loss ~5). Small weights give an "unsure" start near ln(7) = 1.95.
    head = model.get_classifier()
    nn.init.trunc_normal_(head.weight, std=0.02)
    nn.init.zeros_(head.bias)
    return model
