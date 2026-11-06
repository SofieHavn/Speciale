import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from modeling.models.vanilla_single import VanillaSingle
from modeling.models.simple_hierarchical import SimpleHierarchical
from modeling.data_processing.preparation import (
    BjergePreparationStrategy,
    CropAndWeedPreparationStrategy,
    IP102PreparationStrategy,
)
from modeling.data_processing.validation_transform import ValidationTransform
from modeling.entities.bbox import Bbox

class HierarchicalGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.forward_handle = self.target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, input, output):
        self.activations = output.detach()
        output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):
        self.gradients = gradient.detach()

    def generate(self, input_tensor, level="species", class_idx=None):
        self.model.eval()
        
        preds = self.model(input_tensor)
        output = preds[level]
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")
        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = gradients.mean(dim=(1, 2))  # (C,)
        cam = (weights[:, None, None] * activations).sum(dim=0)
        cam = F.relu(cam)
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy(), class_idx

    def close(self):
        self.forward_handle.remove()

def overlay_cam_on_image(image, cam, alpha=0.5):
    image = image.convert("RGB")
    cam_pixels: np.ndarray = np.asarray(255 * cam, dtype=np.uint8)
    cam_image = Image.fromarray(cam_pixels).resize(
        image.size,
        Image.Resampling.BILINEAR,
    )
    cam_resized = np.asarray(cam_image, dtype=np.float32) / 255.0
    heatmap = plt.get_cmap("jet")(cam_resized)[..., :3]
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.uint8(
        255 * np.clip(alpha * heatmap + (1 - alpha) * image_array, 0, 1)
    )


def load_label_mappings(hierarchy):
    levels = ("order", "family", "genus", "species")
    return {
        level: {
            name: index
            for index, name in enumerate(sorted(hierarchy[level].dropna().unique()))
        }
        for level in levels
    }


def get_target_classes(hierarchy, target_species, mappings):
    species_rows = hierarchy[
        hierarchy["species"].astype(str).str.strip() == target_species.strip()
    ]
    if species_rows.empty:
        raise ValueError(f"Species {target_species!r} is not in the hierarchy")

    target_names = {}
    target_class_indices = {}
    for level in ("order", "family", "genus", "species"):
        names = species_rows[level].dropna().unique()
        if len(names) != 1:
            raise ValueError(
                f"Species {target_species!r} does not have one unique {level} label"
            )
        target_names[level] = names[0]
        target_class_indices[level] = mappings[level][names[0]]
    return target_names, target_class_indices


def get_cnw_target_bbox(bbox_dir, image_path, hierarchy, target_species):
    species_rows = hierarchy[
        hierarchy["species"].astype(str).str.strip() == target_species.strip()
    ]
    if species_rows.empty:
        raise ValueError(f"Species {target_species!r} is not in the CNW hierarchy")

    target_ids = set(
        pd.to_numeric(species_rows["scientific_label_id"], errors="coerce")
        .dropna()
        .astype(int)
    )
    bbox_path = Path(bbox_dir) / f"{image_path.stem}.csv"
    if not bbox_path.is_file():
        raise FileNotFoundError(f"CNW bbox annotation does not exist: {bbox_path}")

    with bbox_path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) != 7:
                continue
            left, top, right, bottom, label_id = map(int, row[:5])
            if label_id in target_ids:
                return Bbox(left, top, right, bottom)

    raise ValueError(
        f"No CNW bbox for species {target_species!r} in {bbox_path}"
    )


def load_model(checkpoint_path, class_counts, device, model_name):
    backbone = models.resnet50(weights=None)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    state_dict = checkpoint["model_state_dict"]
    checkpoint_class_counts = {
        level: state_dict[f"{level}_classifier.weight"].shape[0]
        for level in class_counts
    }
    for level, class_count in class_counts.items():
        if checkpoint_class_counts[level] < class_count:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has {checkpoint_class_counts[level]} "
                f"{level} outputs but model hierarchy requires {class_count}"
            )

    model_classes = {
        "vanilla_single": VanillaSingle,
        "simple_hierarchical": SimpleHierarchical,
    }
    model_class = model_classes[model_name]
    model = model_class(backbone, checkpoint_class_counts).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run_grad_cam(image_path, checkpoint_path, hierarchy_path, output_path,
                 target_species="Xylocopa iris", model_hierarchy_path=None,
                 model_name="vanilla_single", dataset="gbif", bbox_dir=None):
    model_hierarchy_path = model_hierarchy_path or hierarchy_path
    for path in (image_path, checkpoint_path, hierarchy_path, model_hierarchy_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file does not exist: {path}")

    hierarchy = pd.read_csv(hierarchy_path)
    model_hierarchy = pd.read_csv(model_hierarchy_path)
    mappings = load_label_mappings(model_hierarchy)
    target_mappings = load_label_mappings(hierarchy)
    target_names, target_class_indices = get_target_classes(
        hierarchy,
        target_species,
        target_mappings,
    )
    class_counts = {level: len(mapping) for level, mapping in mappings.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint_path, class_counts, device, model_name)

    validation_transform = ValidationTransform()
    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB")
        if dataset == "cnw":
            if bbox_dir is None:
                raise ValueError("--bbox-dir is required when dataset is cnw")
            bbox = get_cnw_target_bbox(
                bbox_dir,
                image_path,
                hierarchy,
                target_species,
            )
            cnw_strategy = CropAndWeedPreparationStrategy(
                bbox_dir_path=str(bbox_dir),
                image_dir_path=str(image_path.parent),
                hierarchy_path=str(hierarchy_path),
            )
            prepared_image = cnw_strategy.prepare_image(image, bbox)
        elif dataset == "bjerge":
            bjerge_strategy = BjergePreparationStrategy(
                image_dir_path=None,
                hierarchy_path=str(hierarchy_path),
                prepared_data_path=None,
            )
            prepared_image = bjerge_strategy.prepare_image(image)
        elif dataset == "ip102":
            ip102_strategy = IP102PreparationStrategy(
                image_dir_path=None,
                hierarchy_path=str(hierarchy_path),
                prepared_data_path=None,
            )
            prepared_image = ip102_strategy.prepare_image(image)
        else:
            prepared_image = image
        model_image, transformed_image = validation_transform.prepare(prepared_image)
        input_tensor = transformed_image.unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(input_tensor)
    index_to_name = {
        level: {index: name for name, index in mapping.items()}
        for level, mapping in mappings.items()
    }
    predicted_indices = {
        level: int(logits.argmax(dim=1).item())
        for level, logits in predictions.items()
    }
    predicted_names = {
        level: index_to_name[level].get(index, "Unknown class")
        for level, index in predicted_indices.items()
    }
    cam_target_indices = {
        level: mappings[level].get(target_names[level], predicted_indices[level])
        for level in ("order", "family", "genus", "species")
    }
    cam_target_names = {
        level: index_to_name[level][index]
        for level, index in cam_target_indices.items()
    }

    grad_cam = HierarchicalGradCAM(model, model.features[-1])
    try:
        cams = {
            level: grad_cam.generate(
                input_tensor,
                level=level,
                class_idx=cam_target_indices[level],
            )[0]
            for level in ("order", "family", "genus", "species")
        }
    finally:
        grad_cam.close()

    print(f"Device: {device}")
    print(f"Grad-CAM target species: {target_species}")
    for level, logits in predictions.items():
        print(f"Predicted {level}: {predicted_names[level]}")

    predicted_species = predicted_names["species"]
    if predicted_species == target_species:
        prediction_result = f"Correct prediction: {target_species}"
    else:
        prediction_result = (
            f"Misclassification: {target_species} predicted as {predicted_species}"
        )
    print(prediction_result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 6, figsize=(30, 6))
    fig.suptitle(prediction_result)
    with Image.open(image_path) as image_file:
        axes[0].imshow(image_file.convert("RGB"))
    axes[0].set_title("Original image")
    axes[1].imshow(model_image)
    axes[1].set_title(
        "Model input\n(Bjerge padding + validation transform)"
        if dataset == "bjerge"
        else "Model input\n(validation transform)"
    )
    for axis, level in zip(axes[2:], ("order", "family", "genus", "species")):
        axis.imshow(overlay_cam_on_image(model_image, cams[level]))
        axis.set_title(
                f"{level.title()}\nActual: {target_names[level]}\n"
                f"CAM: {cam_target_names[level]}\nPredicted: {predicted_names[level]}"
        )
    for axis in axes:
        axis.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Grad-CAM visualization: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a species Grad-CAM visualization for one insect image."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "../insects/checkpoints/vanilla_single/checkpoint_epoch_25.pt",
    )
    parser.add_argument(
        "--hierarchy",
        type=Path,
        default=PROJECT_ROOT / "../insects/occurrences.csv",
    )
    parser.add_argument("--model-hierarchy", type=Path, default=None)
    parser.add_argument(
        "--model",
        choices=["vanilla_single", "simple_hierarchical"],
        default="vanilla_single",
    )
    parser.add_argument(
        "--dataset",
        choices=["gbif", "cnw", "ip102", "bjerge"],
        default="gbif",
    )
    parser.add_argument("--bbox-dir", type=Path, default=None)
    parser.add_argument("--target-species", default="Xylocopa iris")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    output_path = args.output or args.image.with_name(
        f"{args.image.stem}_gradcam.png"
    )
    run_grad_cam(
        args.image,
        args.checkpoint,
        args.hierarchy,
        output_path,
        args.target_species,
        args.model_hierarchy,
        args.model,
        args.dataset,
        args.bbox_dir,
    )

if __name__ == "__main__":
    main()