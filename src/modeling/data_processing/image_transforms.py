from torchvision import transforms


def evaluation_geometry():
    return (transforms.Resize(224), transforms.CenterCrop(224))
