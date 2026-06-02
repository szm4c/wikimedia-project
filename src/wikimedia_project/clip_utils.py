"""Shared CLIP inference utilities for teacher and student pipelines."""
from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from wikimedia_project.data import _wikimedia_cache_filename, wikimedia_thumb_url

_HTTP_HEADERS = {
    "User-Agent": "WikimediaProject/1.0 (research; https://github.com/wikimedia)"
}
LOGGER = logging.getLogger(__name__)


def load_clip(
    model_name: str = "openai/clip-vit-base-patch32",
    device: str | None = None,
) -> tuple[CLIPModel, CLIPProcessor, str]:
    """Load CLIP model and processor onto the specified device.

    Returns:
        (model, processor, device) tuple.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()
    return model, processor, device


def _load_image(
    image_path: str,
    max_size: int = 512,
    cache_dir: Path | None = None,
) -> Image.Image:
    """Load a PIL image from URL (with optional local cache) or local file path."""
    if image_path.startswith(("http://", "https://")):
        if cache_dir is not None:
            cached = cache_dir / _wikimedia_cache_filename(image_path)
            if cached.exists():
                img = Image.open(cached).convert("RGB")
                img.thumbnail((max_size, max_size))
                return img
        fetch_url = wikimedia_thumb_url(image_path)
        req = Request(fetch_url, headers=_HTTP_HEADERS)
        with urlopen(req, timeout=20) as response:
            img = Image.open(BytesIO(response.read())).convert("RGB")
    else:
        img = Image.open(Path(image_path)).convert("RGB")
    img.thumbnail((max_size, max_size))
    return img


def clip_zeroshot_from_pil(
    pil_images: list[Image.Image],
    pos_prompts: list[str],
    neg_prompts: list[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    batch_size: int = 16,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-shot CLIP scoring with a single image encoder pass.

    Returns probs and L2-normalised embeddings from the same forward pass,
    avoiding running the image encoder twice.

    Args:
        pil_images: List of RGB PIL images.
        pos_prompts: Text prompts for the positive class.
        neg_prompts: Text prompts for the negative class.
        model: Loaded CLIPModel.
        processor: Loaded CLIPProcessor.
        batch_size: Inference batch size.
        device: Torch device string.

    Returns:
        (probs, embeddings) — shapes (N,) and (N, 512).
    """
    all_prompts = pos_prompts + neg_prompts
    text_inputs = processor(text=all_prompts, return_tensors="pt", padding=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    with torch.no_grad():
        text_out = model.text_model(**text_inputs)
        text_feats = model.text_projection(text_out.pooler_output)
        text_feats = F.normalize(text_feats, p=2, dim=1)

    n_pos = len(pos_prompts)
    pos_text = text_feats[:n_pos]
    neg_text = text_feats[n_pos:]

    probs_all: list[np.ndarray] = []
    embeds_all: list[np.ndarray] = []

    for start in range(0, len(pil_images), batch_size):
        chunk = pil_images[start : start + batch_size]
        inputs = processor(images=chunk, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            vision_out = model.vision_model(pixel_values=pixel_values)
            img_feats = model.visual_projection(vision_out.pooler_output)
            img_feats = F.normalize(img_feats, p=2, dim=1)

        pos_sim = (img_feats @ pos_text.T).mean(dim=1)
        neg_sim = (img_feats @ neg_text.T).mean(dim=1)
        logits = torch.stack([neg_sim, pos_sim], dim=1) * 100.0
        probs = torch.softmax(logits, dim=1)[:, 1]

        probs_all.append(probs.cpu().numpy())
        embeds_all.append(img_feats.cpu().numpy())

    return np.concatenate(probs_all), np.concatenate(embeds_all, axis=0)


def clip_zeroshot_from_paths(
    image_paths: list[str],
    pos_prompts: list[str],
    neg_prompts: list[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    batch_size: int = 16,
    device: str = "cpu",
    cache_dir: Path | None = None,
    max_size: int = 512,
    max_failure_ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """Zero-shot CLIP scoring from local paths/URLs with load-failure tracking."""
    if max_failure_ratio is not None and not (0.0 <= max_failure_ratio <= 1.0):
        raise ValueError("max_failure_ratio must be in [0, 1] when provided.")

    if not image_paths:
        embed_dim = int(model.visual_projection.out_features)
        return np.empty((0,), dtype=np.float32), np.empty((0, embed_dim), dtype=np.float32), []

    pil_images: list[Image.Image] = []
    ok_mask: list[bool] = []
    failed_paths: list[str] = []
    for path in image_paths:
        try:
            pil_images.append(_load_image(path, max_size=max_size, cache_dir=cache_dir))
            ok_mask.append(True)
        except (FileNotFoundError, OSError, HTTPError, URLError, TimeoutError) as exc:
            pil_images.append(Image.new("RGB", (224, 224), color=(0, 0, 0)))
            ok_mask.append(False)
            failed_paths.append(path)
            LOGGER.warning(
                "Image load failed for '%s' (%s). Using black placeholder.",
                path,
                type(exc).__name__,
            )

    failed_count = len(failed_paths)
    if failed_count > 0:
        LOGGER.warning(
            "Zero-shot scoring had %s/%s image load failures.",
            failed_count,
            len(image_paths),
        )

    if max_failure_ratio is not None and image_paths:
        failure_ratio = failed_count / len(image_paths)
        if failure_ratio > max_failure_ratio:
            raise RuntimeError(
                "Image load failure ratio exceeded threshold: "
                f"{failed_count}/{len(image_paths)} = {failure_ratio:.3f} > {max_failure_ratio:.3f}."
            )

    probs, embeddings = clip_zeroshot_from_pil(
        pil_images=pil_images,
        pos_prompts=pos_prompts,
        neg_prompts=neg_prompts,
        model=model,
        processor=processor,
        batch_size=batch_size,
        device=device,
    )
    return probs, embeddings, ok_mask


def clip_embed_from_paths(
    image_paths: list[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    batch_size: int = 16,
    device: str = "cpu",
    cache_dir: Path | None = None,
    max_size: int = 512,
    max_failure_ratio: float | None = None,
) -> tuple[np.ndarray, list[bool]]:
    """Extract CLIP embeddings from file paths or URLs.

    On load failure substitutes a black placeholder image and records False in ok_mask.

    Args:
        image_paths: List of local file paths or Wikimedia URLs.
        model: Loaded CLIPModel.
        processor: Loaded CLIPProcessor.
        batch_size: Inference batch size.
        device: Torch device string.
        cache_dir: Optional local image cache directory.
        max_size: Maximum image dimension before CLIP resize.

    Returns:
        (embeddings, ok_mask) — shapes (N, 512) and list of bool.
    """
    if max_failure_ratio is not None and not (0.0 <= max_failure_ratio <= 1.0):
        raise ValueError("max_failure_ratio must be in [0, 1] when provided.")

    if not image_paths:
        embed_dim = int(model.visual_projection.out_features)
        return np.empty((0, embed_dim), dtype=np.float32), []

    embeds_all: list[np.ndarray] = []
    ok_mask: list[bool] = []
    failed_paths: list[str] = []

    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start : start + batch_size]
        images: list[Image.Image] = []
        local_ok: list[bool] = []

        for p in chunk:
            try:
                images.append(_load_image(str(p), max_size=max_size, cache_dir=cache_dir))
                local_ok.append(True)
            except (FileNotFoundError, OSError, HTTPError, URLError, TimeoutError) as exc:
                images.append(Image.new("RGB", (224, 224), color=(0, 0, 0)))
                local_ok.append(False)
                failed_paths.append(str(p))
                LOGGER.warning(
                    "Image load failed for '%s' (%s). Using black placeholder.",
                    p,
                    type(exc).__name__,
                )

        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            vision_out = model.vision_model(pixel_values=pixel_values)
            img_feats = model.visual_projection(vision_out.pooler_output)
            img_feats = F.normalize(img_feats, p=2, dim=1)

        embeds_all.append(img_feats.cpu().numpy())
        ok_mask.extend(local_ok)

    failed_count = len(failed_paths)
    if failed_count > 0:
        LOGGER.warning(
            "CLIP embedding had %s/%s image load failures.",
            failed_count,
            len(image_paths),
        )

    if max_failure_ratio is not None and image_paths:
        failure_ratio = failed_count / len(image_paths)
        if failure_ratio > max_failure_ratio:
            raise RuntimeError(
                "Image load failure ratio exceeded threshold: "
                f"{failed_count}/{len(image_paths)} = {failure_ratio:.3f} > {max_failure_ratio:.3f}."
            )

    return np.concatenate(embeds_all, axis=0), ok_mask
