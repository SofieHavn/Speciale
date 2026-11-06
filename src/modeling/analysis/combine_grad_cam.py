import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def parse_panel(value):
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError(
            "Panels must use LABEL=IMAGE_PATH format."
        )
    return label.strip(), Path(path.strip())


def resolve_panel_image(species, image_path):
    image_path = Path(image_path)
    if image_path.is_dir():
        species_slug = species.replace(" ", "_")
        candidates = list(image_path.glob(f"{species_slug}_*_gradcam.png"))
        if not candidates:
            raise FileNotFoundError(
                f"No Grad-CAM images for {species!r} in {image_path}"
            )
        return max(candidates, key=lambda candidate: candidate.stat().st_mtime)
    if not image_path.is_file():
        raise FileNotFoundError(f"Panel image does not exist: {image_path}")
    return image_path


def combine_grad_cam_panels(species, panels, output_path):
    if not panels:
        raise ValueError("Provide at least one Grad-CAM panel.")

    loaded_panels = []
    for label, panel_path in panels:
        image_path = resolve_panel_image(species, panel_path)
        with Image.open(image_path) as image_file:
            loaded_panels.append((label, image_file.convert("RGB").copy()))

    figure, axes = plt.subplots(
        len(loaded_panels),
        1,
        figsize=(18, 3.8 * len(loaded_panels)),
        squeeze=False,
    )
    figure.suptitle(f"{species} Grad-CAM comparison", fontsize=18)

    for axis, (label, image) in zip(axes[:, 0], loaded_panels):
        axis.imshow(image, aspect="auto")
        axis.set_title(label, loc="left", fontsize=13, fontweight="bold")
        axis.axis("off")

    figure.tight_layout(rect=(0, 0, 1, 0.98))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Stack Grad-CAM figures for one species into a labeled "
            "model/dataset comparison. Panel paths can be image files or "
            "directories containing species-prefixed Grad-CAM images."
        )
    )
    parser.add_argument("--species", required=True)
    parser.add_argument(
        "--panel",
        action="append",
        type=parse_panel,
        required=True,
        metavar="LABEL=IMAGE_PATH",
        help="Add a row; repeat in the order you want rows displayed.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output_path = combine_grad_cam_panels(args.species, args.panel, args.output)
    print(f"Saved Grad-CAM comparison: {output_path}")


if __name__ == "__main__":
    main()
