"""Gradio demo: upload a skin-lesion photo, get class probabilities and a Grad-CAM heatmap.

Usage: python app/app.py [--run runs/exp_a_baseline]
Educational demo, not a medical device.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `python app/app.py` can import src/

import gradio as gr  # noqa: E402

from src.config import CLASSES, FULL_NAMES  # noqa: E402
from src.evaluate import load_model  # noqa: E402
from src.gradcam import explain  # noqa: E402

DISCLAIMER = (
    "## ⚠️ Educational demo, not a medical device\n"
    "This model was trained on one public dataset (HAM10000, dermoscopic images, mostly lighter skin) and makes mistakes, "
    "especially between melanoma and benign moles. **It cannot tell you whether a lesion is safe. See a dermatologist.**"
)
NOTES = (
    "The heatmap (Grad-CAM) shows which region pushed the model towards its top prediction. "
    "It is a coarse hint, not proof that the model is right. Works best with a close-up dermoscopy-style photo."
)


def make_predict(model):
    """Close over the model so it is loaded once, not on every click."""

    def predict(image):
        if image is None:
            raise gr.Error("Upload an image first.")
        overlay, probs, _ = explain(model, image)  # same val/test preprocessing as evaluation
        labels = {f"{FULL_NAMES[c]} ({c})": float(p) for c, p in zip(CLASSES, probs)}
        return labels, overlay

    return predict


def build_demo(model, examples_dir=ROOT / "app" / "examples"):
    examples = sorted(str(p) for p in Path(examples_dir).glob("*.jpg"))
    with gr.Blocks(title="Skin lesion classifier (educational)") as demo:
        gr.Markdown("# Skin lesion classifier\n" + DISCLAIMER)
        with gr.Row():
            image = gr.Image(type="pil", label="Lesion photo")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="Top 3 predictions")
                heatmap = gr.Image(label="Grad-CAM (red = most evidence for the top class)")
        button = gr.Button("Classify", variant="primary")
        button.click(make_predict(model), inputs=image, outputs=[label, heatmap])
        if examples:
            gr.Examples(examples=examples, inputs=image, outputs=[label, heatmap], fn=make_predict(model), cache_examples=False)
        gr.Markdown(NOTES)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/exp_a_baseline", help="run folder containing best.pt")
    parser.add_argument("--share", action="store_true", help="make a temporary public link")
    args = parser.parse_args()
    model, _, epoch = load_model(ROOT / args.run / "best.pt", "cpu")
    print(f"Loaded {args.run} (best.pt from epoch {epoch}) on CPU")
    build_demo(model).launch(share=args.share)


if __name__ == "__main__":
    main()
