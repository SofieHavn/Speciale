from typing import cast

import torch
from PIL.Image import Image as PILImage
from torchvision import transforms


class ValidationTransform:
    def __init__(self):
        self.image_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
        ])
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
            ),
        ])

    def prepare(self, image: PILImage) -> tuple[PILImage, torch.Tensor]:
        model_image = cast(PILImage, self.image_transform(image))
        model_tensor = cast(torch.Tensor, self.tensor_transform(model_image))
        return model_image, model_tensor

    def __call__(self, image: PILImage) -> torch.Tensor:
        return self.prepare(image)[1]