"""Grad-CAM: which part of the image pushed the model towards a class?

explain(model, pil_img) -> (overlay, probs). The heatmap is only 7x7 cells upsampled to the
image, so it shows the region, not the exact outline. It is a hint, not proof.
"""
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms as T

from src.data import IMAGENET_MEAN, IMAGENET_STD


def view_for_model(pil_img, img_size=224):
    """The crop the model actually sees (same Resize + CenterCrop as the val/test transform)."""
    return T.Compose([T.Resize(round(img_size * 256 / 224)), T.CenterCrop(img_size)])(pil_img.convert("RGB"))


def explain(model, pil_img, target_class=None, img_size=224):
    """Heatmap overlay and class probabilities for one PIL image.

    target_class: index to explain; None explains the predicted class.
    Returns (overlay uint8 HxWx3, probs float array of 7, heatmap float HxW in 0..1).
    """
    model.eval()
    device = next(model.parameters()).device
    crop = view_for_model(pil_img, img_size)
    x = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])(crop).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = model(x).float().softmax(dim=1)[0].cpu().numpy()
    if target_class is None:
        target_class = int(probs.argmax())

    # bn2 is the final 1280 x 7 x 7 feature map (after activation), the one the classifier pools.
    with GradCAM(model=model, target_layers=[model.bn2]) as cam:
        heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_class)])[0]  # needs gradients
    overlay = show_cam_on_image(np.asarray(crop, dtype=np.float32) / 255.0, heatmap, use_rgb=True)
    return overlay, probs, heatmap
