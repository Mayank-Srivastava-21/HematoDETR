"""Preprocessing, geometric augmentations, and synthetic microscopy noise corruptions."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply zero-mean additive Gaussian noise in [0, 1] normalized image space."""
    if sigma <= 0.0:
        return image
    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(0.0, sigma, size=image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 1.0)


def add_salt_and_pepper_noise(
    image: np.ndarray,
    density: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply symmetric Salt & Pepper impulse corruption across spatial pixel locations."""
    if density <= 0.0:
        return image
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"Salt & Pepper density must be in [0, 1], got {density}.")

    generator = rng if rng is not None else np.random.default_rng()
    corrupted = image.copy()
    h, w = corrupted.shape[:2]
    mask = generator.random((h, w))
    half_density = 0.5 * density
    corrupted[mask < half_density] = 1.0
    corrupted[(mask >= half_density) & (mask < density)] = 0.0
    return corrupted


def corrupt_pil_image(
    image: Image.Image,
    noise_type: str | None,
    noise_level: float,
    seed: int = 42,
) -> Image.Image:
    """Apply reproducible noise corruption directly to a PIL RGB image."""
    if noise_type is None or noise_type == "clean" or noise_level <= 0.0:
        return image.convert("RGB")

    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    if noise_type == "gaussian":
        noisy = add_gaussian_noise(arr, sigma=noise_level, rng=rng)
    elif noise_type in ("salt_pepper", "salt_and_pepper", "sp"):
        noisy = add_salt_and_pepper_noise(arr, density=noise_level, rng=rng)
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type!r}")

    uint8_img = np.clip(np.round(noisy * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(uint8_img)


class BloodSmearTransform:
    """Resize to 1024x1024, optionally augment/corrupt, and normalize for detection."""

    def __init__(
        self,
        image_size: int = 1024,
        is_train: bool = False,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.25,
        normalize: bool = True,
        noise_type: str | None = None,
        noise_level: float = 0.0,
        noise_seed: int = 42,
    ) -> None:
        self.image_size = int(image_size)
        self.is_train = is_train
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.normalize = normalize
        self.noise_type = noise_type
        self.noise_level = float(noise_level)
        self.noise_seed = int(noise_seed)

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __call__(
        self,
        image: Image.Image,
        boxes_cxcywh: torch.Tensor,
        sample_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = image.convert("RGB")
        resized = rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        boxes = boxes_cxcywh.clone()

        if self.is_train:
            if torch.rand(1).item() < self.hflip_prob:
                resized = resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if boxes.numel() > 0:
                    boxes[:, 0] = 1.0 - boxes[:, 0]
            if torch.rand(1).item() < self.vflip_prob:
                resized = resized.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                if boxes.numel() > 0:
                    boxes[:, 1] = 1.0 - boxes[:, 1]

        arr = np.asarray(resized, dtype=np.float32) / 255.0

        if self.noise_type and self.noise_type != "clean" and self.noise_level > 0.0:
            rng = np.random.default_rng(self.noise_seed + sample_index)
            if self.noise_type == "gaussian":
                arr = add_gaussian_noise(arr, sigma=self.noise_level, rng=rng)
            elif self.noise_type in ("salt_pepper", "salt_and_pepper", "sp"):
                arr = add_salt_and_pepper_noise(arr, density=self.noise_level, rng=rng)
            else:
                raise ValueError(f"Unsupported noise_type: {self.noise_type!r}")

        tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).contiguous()
        if self.normalize:
            tensor = (tensor - self._mean) / self._std

        return tensor, boxes
