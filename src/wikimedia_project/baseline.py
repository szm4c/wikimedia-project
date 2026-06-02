from __future__ import annotations

import argparse
import logging
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

from wikimedia_project.config import ProjectConfig


LOGGER = logging.getLogger(__name__)


def _safe_tar_members(archive: tarfile.TarFile, extract_dir: Path) -> list[tarfile.TarInfo]:
    """Return validated tar members that do not escape extract_dir."""
    root = extract_dir.resolve()
    safe_members: list[tarfile.TarInfo] = []
    for member in archive.getmembers():
        target = (extract_dir / member.name).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Unsafe archive member path detected: {member.name}")
        safe_members.append(member)
    return safe_members


def configure_logging(level: str = "INFO") -> None:
    """Configure logger for baseline execution.

    Args:
        level: Logging verbosity level name.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def download_file(url: str, destination: Path, overwrite: bool = False) -> Path:
    """Download a file from URL to a destination path.

    Args:
        url: Source URL.
        destination: Output file path.
        overwrite: If True, redownload even if file exists.

    Returns:
        The destination file path.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        LOGGER.info("Archive already exists at %s", destination)
        return destination

    LOGGER.info("Downloading %s -> %s", url, destination)
    urllib.request.urlretrieve(url, destination)
    return destination


def extract_tgz(archive_path: Path, extract_dir: Path, overwrite: bool = False) -> Path:
    """Extract a tgz archive into target directory.

    Args:
        archive_path: Path to .tgz file.
        extract_dir: Extraction directory.
        overwrite: If True, re-extract over existing content.

    Returns:
        Extraction directory path.
    """
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    if extract_dir.exists() and any(extract_dir.iterdir()) and not overwrite:
        LOGGER.info("Extraction directory already populated: %s", extract_dir)
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Extracting %s -> %s", archive_path, extract_dir)
    with tarfile.open(archive_path, mode="r:gz") as tar:
        tar.extractall(path=extract_dir, members=_safe_tar_members(tar, extract_dir))

    return extract_dir


def list_image_files(image_root: Path) -> list[Path]:
    """List image files in deterministic sorted order.

    Args:
        image_root: Root directory containing extracted images.

    Returns:
        List of image file paths sorted by normalized relative path.
    """
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    image_files = [
        p
        for p in image_root.rglob("*")
        if p.is_file() and p.suffix.lower() in valid_ext
    ]
    image_files.sort(key=lambda p: p.relative_to(image_root).as_posix().lower())

    if not image_files:
        raise ValueError(f"No image files found under {image_root}")

    return image_files


def _build_candidate_labels(cfg: ProjectConfig) -> tuple[list[str], set[str], set[str]]:
    outdoor = cfg.baseline.get(
        "outdoor_prompts",
        [
            "a photo taken outside",
            "an outdoor scene",
            "a landscape photo",
            "a street scene outdoors",
        ],
    )
    non_outdoor = cfg.baseline.get(
        "non_outdoor_prompts",
        [
            "a photo taken indoors",
            "an indoor scene",
            "a product photo",
            "a screenshot or diagram",
        ],
    )

    labels = [*outdoor, *non_outdoor]
    return labels, set(outdoor), set(non_outdoor)


def run_zero_shot_classification(
    image_files: list[Path],
    cfg: ProjectConfig,
) -> pd.DataFrame:
    """Run CLIP-like zero-shot image classification on image files.

    Args:
        image_files: Ordered image file list.
        cfg: Project configuration.

    Returns:
        DataFrame containing labels and confidence-like scores.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "transformers is required for baseline zero-shot classification. "
            "Install dependencies from requirements.txt."
        ) from exc

    model_name = cfg.baseline.get("model_name", "openai/clip-vit-base-patch32")
    threshold = float(cfg.baseline.get("threshold", 0.5))
    labels, outdoor_set, non_outdoor_set = _build_candidate_labels(cfg)

    LOGGER.info("Loading zero-shot model: %s", model_name)
    clf = pipeline("zero-shot-image-classification", model=model_name)

    rows: list[dict[str, float | int | str]] = []
    total = len(image_files)
    for idx, path in enumerate(image_files, start=1):
        result = clf(path.as_posix(), candidate_labels=labels)
        score_map = {r["label"]: float(r["score"]) for r in result}

        outdoor_score = float(sum(score_map.get(label, 0.0) for label in outdoor_set))
        non_outdoor_score = float(sum(score_map.get(label, 0.0) for label in non_outdoor_set))
        denom = outdoor_score + non_outdoor_score
        pred_prob = outdoor_score / denom if denom > 0 else 0.5
        pred_label = int(pred_prob >= threshold)

        rows.append(
            {
                "image_path": path.as_posix(),
                "image_name": path.name,
                "outdoor_score": outdoor_score,
                "non_outdoor_score": non_outdoor_score,
                "pred_prob": pred_prob,
                "pred_label": pred_label,
            }
        )

        if idx % 25 == 0 or idx == total:
            LOGGER.info("Processed %s/%s images", idx, total)

    return pd.DataFrame(rows)


def write_submission_txt(predictions: pd.DataFrame, output_path: Path, identifier: str) -> Path:
    """Write required submission format.

    Args:
        predictions: DataFrame containing pred_label column.
        output_path: Destination txt path.
        identifier: Identifier for first line of submission.

    Returns:
        Output path for written submission file.
    """
    if "pred_label" not in predictions.columns:
        raise ValueError("Predictions DataFrame must include 'pred_label' column.")

    labels = predictions["pred_label"].astype(int)
    if not labels.isin([0, 1]).all():
        raise ValueError("Submission labels must be binary 0/1 values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [identifier, *labels.astype(str).tolist()]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return output_path


def run_baseline(config_path: str, skip_download: bool = False, overwrite: bool = False) -> pd.DataFrame:
    """Run end-to-end minimal baseline pipeline.

    Args:
        config_path: Path to YAML config.
        skip_download: If True, skip test archive download/extract.
        overwrite: If True, force redownload/re-extract.

    Returns:
        Prediction DataFrame.
    """
    cfg = ProjectConfig.from_yaml(config_path)

    test_url = cfg.paths.get(
        "test_set_url",
        "https://home.ipipan.waw.pl/sj/AdvML/Wikimedia_project/test_set.tgz",
    )
    archive_path = Path(cfg.paths.get("test_archive", "data/raw/test_set.tgz"))
    extract_dir = Path(cfg.paths.get("test_extract_dir", "data/raw/test_set"))
    submission_path = Path(cfg.paths.get("submission_output", "reports/submission.txt"))
    debug_csv_path = Path(cfg.paths.get("debug_output", "reports/debug_predictions.csv"))
    identifier = str(cfg.submission.get("identifier", "my_identifier"))

    if not skip_download:
        download_file(test_url, archive_path, overwrite=overwrite)
        extract_tgz(archive_path, extract_dir, overwrite=overwrite)

    image_root = Path(cfg.paths.get("test_images_dir", extract_dir.as_posix()))
    image_files = list_image_files(image_root)
    LOGGER.info("Found %s test images", len(image_files))

    pred_df = run_zero_shot_classification(image_files, cfg)
    write_submission_txt(pred_df, submission_path, identifier=identifier)

    debug_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(debug_csv_path, index=False)
    LOGGER.info("Wrote debug predictions to %s", debug_csv_path)
    LOGGER.info("Wrote submission to %s", submission_path)

    return pred_df


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for baseline execution."""
    parser = argparse.ArgumentParser(description="Run minimal Wikimedia zero-shot baseline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading/extracting test archive.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force overwrite for archive download and extraction.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (e.g. INFO, DEBUG).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for baseline pipeline."""
    args = parse_args()
    configure_logging(args.log_level)
    pred_df = run_baseline(
        config_path=args.config,
        skip_download=args.skip_download,
        overwrite=args.overwrite,
    )
    LOGGER.info("Baseline complete. Prediction rows: %s", len(pred_df))


if __name__ == "__main__":
    main()