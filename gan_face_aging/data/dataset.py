"""UTKFaceDataset and age_to_group utility for loading and labelling face images."""

import logging
import os
import re
from typing import Callable, Optional

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

# Age group boundaries: each tuple is (min_age_inclusive, max_age_inclusive)
AGE_GROUPS = [(0, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 116)]

# Regex for valid UTKFace filenames: age_gender_race_datetime.jpg
_FILENAME_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_\d+\.jpg$")


def age_to_group(age: int) -> int:
    """Map integer age [0, 116] to group index [0, 6].

    Args:
        age: Integer age value.

    Returns:
        Group index in [0, 6].

    Raises:
        ValueError: If age is outside the range [0, 116].
    """
    if age < 0 or age > 116:
        raise ValueError(f"Age must be in [0, 116], got {age}")
    for idx, (lo, hi) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return idx
    # Should never reach here given the range check above, but be safe.
    raise ValueError(f"Age must be in [0, 116], got {age}")


class UTKFaceDataset(Dataset):
    """PyTorch Dataset for the UTKFace dataset.

    Parses filenames of the form ``<age>_<gender>_<race>_<datetime>.jpg``,
    maps each valid image to an age-group index, and returns
    ``(image_tensor, age_group_index)`` pairs.

    Args:
        root_dir: Path to the directory containing UTKFace ``.jpg`` files.
        transform: Optional torchvision transform applied to each PIL image.
        augment: Unused here (augmentation is baked into the transform passed
            in); kept for API symmetry with ``build_transforms(augment=...)``.

    Raises:
        FileNotFoundError: If ``root_dir`` does not exist or contains no valid
            images after filtering.
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        augment: bool = False,
    ) -> None:
        self.root_dir = root_dir
        self.transform = transform
        self.augment = augment

        # Validate that the directory exists.
        if not os.path.isdir(root_dir):
            raise FileNotFoundError(
                f"Dataset directory '{root_dir}' is missing or empty"
            )

        self._samples: list[tuple[str, int]] = []  # (filepath, age_group_index)

        for filename in sorted(os.listdir(root_dir)):
            match = _FILENAME_RE.match(filename)
            if not match:
                logging.warning(f"Skipping {filename}: invalid format")
                continue

            age = int(match.group(1))
            if age < 0 or age > 116:
                logging.warning(f"Skipping {filename}: age {age} out of range")
                continue

            age_group = age_to_group(age)
            filepath = os.path.join(root_dir, filename)
            self._samples.append((filepath, age_group))

        if not self._samples:
            raise FileNotFoundError(
                f"Dataset directory '{root_dir}' is missing or empty"
            )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        """Return ``(image_tensor, age_group_index)`` for the given index.

        Args:
            idx: Index into the dataset.

        Returns:
            A tuple of ``(image_tensor, age_group_index)`` where
            ``image_tensor`` has shape ``(3, H, W)`` after the transform.
        """
        filepath, age_group = self._samples[idx]
        image = Image.open(filepath).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, age_group
