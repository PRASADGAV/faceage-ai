"""Image transform pipeline builder for training and inference preprocessing."""

from torchvision import transforms


def build_transforms(augment: bool = False) -> transforms.Compose:
    """
    Returns a torchvision transform pipeline.

    When augment=True:
      Resize(128, 128) → RandomHorizontalFlip(p=0.5) → ToTensor()
      → Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    When augment=False:
      Resize(128, 128) → ToTensor()
      → Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    The Normalize step maps pixel values from [0, 1] (after ToTensor) to [-1, 1].

    Args:
        augment: If True, include RandomHorizontalFlip(p=0.5) for training augmentation.

    Returns:
        A torchvision.transforms.Compose pipeline.
    """
    pipeline = [transforms.Resize((128, 128))]

    if augment:
        pipeline.append(transforms.RandomHorizontalFlip(p=0.5))

    pipeline.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    return transforms.Compose(pipeline)
