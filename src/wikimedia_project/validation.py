from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from wikimedia_project.config import ProjectConfig
from wikimedia_project.data import read_table, write_table


LOGGER = logging.getLogger(__name__)


def configure_logging(level: str = "INFO") -> None:
    """Configure module logging.

    Args:
        level: Logging level name.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def build_validation_dataset(
    input_table_path: str | Path,
    output_table_path: str | Path,
    sample_size: int,
    seed: int,
    image_id_col: str,
    image_path_col: str,
    caption_col: str,
    exclude_ids_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build deterministic frozen validation sample for benchmark evaluation.

    Args:
        input_table_path: Candidate pool table path.
        output_table_path: Output benchmark table path.
        sample_size: Number of sampled rows.
        seed: Sampling seed.
        image_id_col: Source image-id column.
        image_path_col: Source image-path/URL column.
        caption_col: Source caption column.
        exclude_ids_path: Optional CSV/Parquet with image IDs to exclude.

    Returns:
        Sampled benchmark DataFrame.
    """
    pool = read_table(input_table_path)
    required = {image_id_col, image_path_col}
    missing = required - set(pool.columns)
    if missing:
        raise ValueError(f"Input pool is missing required columns: {sorted(missing)}")

    if image_id_col in pool.columns:
        pool = pool.drop_duplicates(subset=[image_id_col]).copy()

    if exclude_ids_path is not None:
        excluded = read_table(exclude_ids_path)
        if image_id_col not in excluded.columns:
            raise ValueError(
                f"Exclude table must include '{image_id_col}' column."
            )
        exclude_ids = set(excluded[image_id_col].astype(str))
        pool = pool[~pool[image_id_col].astype(str).isin(exclude_ids)].copy()

    if len(pool) < sample_size:
        raise ValueError(
            f"Requested sample_size={sample_size}, but only {len(pool)} rows available."
        )

    sample = pool.sample(n=sample_size, random_state=seed).copy()
    sample = sample.sort_values(by=image_id_col).reset_index(drop=True)

    if caption_col not in sample.columns:
        sample[caption_col] = ""

    benchmark = pd.DataFrame(
        {
            "benchmark_index": range(len(sample)),
            "image_id": sample[image_id_col].astype(str),
            "image_path": sample[image_path_col].astype(str),
            "caption": sample[caption_col].fillna("").astype(str),
            "teacher_label": pd.Series([None] * len(sample), dtype="object"),
            "teacher_confidence": pd.Series([None] * len(sample), dtype="object"),
            "teacher_rationale": pd.Series([None] * len(sample), dtype="object"),
            "final_label": pd.Series([None] * len(sample), dtype="object"),
        }
    )

    write_table(benchmark, output_table_path)
    LOGGER.info("Validation benchmark written: %s rows -> %s", len(benchmark), output_table_path)
    return benchmark


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float | int]:
    """Compute binary classification metrics.

    Args:
        y_true: Reference labels.
        y_pred: Predicted labels.

    Returns:
        Metrics dictionary.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "rows": int(len(y_true)),
    }


def _compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float | int]:
    """Backward-compatible private alias for compute_metrics."""
    return compute_metrics(y_true, y_pred)


def evaluate_teacher_student(
    benchmark_path: str | Path,
    teacher_predictions_path: str | Path,
    student_predictions_path: str | Path,
    output_metrics_path: str | Path,
    output_disagreements_path: str | Path,
    reference_label_col: str,
) -> dict[str, dict[str, float | int]]:
    """Evaluate teacher and student predictions against frozen benchmark labels.

    Args:
        benchmark_path: Benchmark table containing reference labels.
        teacher_predictions_path: Teacher predictions with image_id and pred_label.
        student_predictions_path: Student predictions with image_id and pred_label.
        output_metrics_path: JSON output for metrics.
        output_disagreements_path: CSV output for disagreement rows.
        reference_label_col: Reference label column in benchmark table.

    Returns:
        Nested metrics dictionary for teacher and student.
    """
    benchmark = read_table(benchmark_path)
    teacher_pred = read_table(teacher_predictions_path)
    student_pred = read_table(student_predictions_path)

    for frame, name in ((benchmark, "benchmark"), (teacher_pred, "teacher"), (student_pred, "student")):
        if "image_id" not in frame.columns:
            raise ValueError(f"{name} table must include 'image_id' column.")

    if reference_label_col not in benchmark.columns:
        raise ValueError(
            f"Benchmark table must include reference label column '{reference_label_col}'."
        )
    if "pred_label" not in teacher_pred.columns or "pred_label" not in student_pred.columns:
        raise ValueError("Teacher and student prediction tables must include 'pred_label' column.")

    benchmark = benchmark.copy()
    teacher_pred = teacher_pred.copy()
    student_pred = student_pred.copy()

    benchmark["image_id"] = benchmark["image_id"].astype(str)
    teacher_pred["image_id"] = teacher_pred["image_id"].astype(str)
    student_pred["image_id"] = student_pred["image_id"].astype(str)

    teacher_dupes = int(teacher_pred["image_id"].duplicated().sum())
    student_dupes = int(student_pred["image_id"].duplicated().sum())
    if teacher_dupes > 0:
        raise ValueError(
            f"Teacher predictions contain duplicate image_id values ({teacher_dupes} duplicates)."
        )
    if student_dupes > 0:
        raise ValueError(
            f"Student predictions contain duplicate image_id values ({student_dupes} duplicates)."
        )

    merged = benchmark[["image_id", reference_label_col]].copy()
    merged = merged[merged[reference_label_col].notna()].copy()
    expected_rows = len(merged)

    merged = merged.merge(
        teacher_pred[["image_id", "pred_label"]].rename(columns={"pred_label": "teacher_pred_label"}),
        on="image_id",
        how="left",
    )
    merged = merged.merge(
        student_pred[["image_id", "pred_label"]].rename(columns={"pred_label": "student_pred_label"}),
        on="image_id",
        how="left",
    )

    missing_teacher = int(merged["teacher_pred_label"].isna().sum())
    missing_student = int(merged["student_pred_label"].isna().sum())
    if missing_teacher > 0 or missing_student > 0:
        raise ValueError(
            "Prediction coverage is incomplete for benchmark rows: "
            f"missing teacher={missing_teacher}, missing student={missing_student}, "
            f"expected_rows={expected_rows}."
        )

    merged = merged.dropna(subset=["teacher_pred_label", "student_pred_label"]).copy()
    merged[reference_label_col] = merged[reference_label_col].astype(int)
    merged["teacher_pred_label"] = merged["teacher_pred_label"].astype(int)
    merged["student_pred_label"] = merged["student_pred_label"].astype(int)

    invalid_ref = merged[~merged[reference_label_col].isin([0, 1])]
    if not invalid_ref.empty:
        raise ValueError("Reference labels must contain only 0/1 values.")

    invalid_teacher = merged[~merged["teacher_pred_label"].isin([0, 1])]
    if not invalid_teacher.empty:
        raise ValueError("Teacher predictions must contain only 0/1 values.")

    invalid_student = merged[~merged["student_pred_label"].isin([0, 1])]
    if not invalid_student.empty:
        raise ValueError("Student predictions must contain only 0/1 values.")

    teacher_metrics = compute_metrics(merged[reference_label_col], merged["teacher_pred_label"])
    student_metrics = compute_metrics(merged[reference_label_col], merged["student_pred_label"])
    metrics = {
        "teacher": teacher_metrics,
        "student": student_metrics,
    }

    disagreement = merged[
        merged["teacher_pred_label"] != merged["student_pred_label"]
    ].copy()

    out_metrics = Path(output_metrics_path)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    out_disagreement = Path(output_disagreements_path)
    out_disagreement.parent.mkdir(parents=True, exist_ok=True)
    disagreement.to_csv(out_disagreement, index=False)

    LOGGER.info("Evaluation metrics written: %s", out_metrics)
    LOGGER.info("Disagreement rows written: %s (%s rows)", out_disagreement, len(disagreement))
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Validation benchmark build/evaluate utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build frozen validation benchmark.")
    build_parser.add_argument("--config", type=str, default="configs/default.yaml")
    build_parser.add_argument("--input-table", type=str, default=None)
    build_parser.add_argument("--output-table", type=str, default=None)
    build_parser.add_argument("--exclude-ids", type=str, default=None)
    build_parser.add_argument("--sample-size", type=int, default=None)
    build_parser.add_argument("--log-level", type=str, default="INFO")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate teacher vs student.")
    eval_parser.add_argument("--config", type=str, default="configs/default.yaml")
    eval_parser.add_argument("--benchmark", type=str, default=None)
    eval_parser.add_argument("--teacher-predictions", type=str, default=None)
    eval_parser.add_argument("--student-predictions", type=str, default=None)
    eval_parser.add_argument("--output-metrics", type=str, default=None)
    eval_parser.add_argument("--output-disagreements", type=str, default=None)
    eval_parser.add_argument("--reference-label-col", type=str, default=None)
    eval_parser.add_argument("--log-level", type=str, default="INFO")

    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    configure_logging(args.log_level)
    cfg = ProjectConfig.from_yaml(args.config)
    validation_cfg = cfg.validation if isinstance(cfg.validation, dict) else {}

    if args.command == "build":
        input_table = args.input_table or cfg.paths.get("validation_pool_input")
        output_table = args.output_table or cfg.paths.get("validation_dataset")
        exclude_ids = args.exclude_ids or cfg.paths.get("validation_exclude_ids")
        sample_size = args.sample_size or int(validation_cfg.get("sample_size", 300))

        if input_table is None or output_table is None:
            raise ValueError("Validation build requires input and output table paths.")

        image_id_col = str(validation_cfg.get("image_id_col", "image_id"))
        image_path_col = str(validation_cfg.get("image_path_col", "image_path"))
        caption_col = str(validation_cfg.get("caption_col", "caption"))

        build_validation_dataset(
            input_table_path=input_table,
            output_table_path=output_table,
            sample_size=sample_size,
            seed=cfg.seed,
            image_id_col=image_id_col,
            image_path_col=image_path_col,
            caption_col=caption_col,
            exclude_ids_path=exclude_ids,
        )
        return

    benchmark = args.benchmark or cfg.paths.get("validation_dataset")
    teacher_predictions = args.teacher_predictions or cfg.paths.get("teacher_validation_predictions")
    student_predictions = args.student_predictions or cfg.paths.get("student_validation_predictions")
    output_metrics = args.output_metrics or cfg.paths.get("validation_metrics_output")
    output_disagreements = args.output_disagreements or cfg.paths.get(
        "validation_disagreements_output"
    )
    reference_label_col = args.reference_label_col or str(validation_cfg.get("reference_label_col", "final_label"))

    if not all([benchmark, teacher_predictions, student_predictions, output_metrics, output_disagreements]):
        raise ValueError("Validation evaluate requires benchmark, teacher/student predictions, and output paths.")

    evaluate_teacher_student(
        benchmark_path=benchmark,
        teacher_predictions_path=teacher_predictions,
        student_predictions_path=student_predictions,
        output_metrics_path=output_metrics,
        output_disagreements_path=output_disagreements,
        reference_label_col=reference_label_col,
    )


if __name__ == "__main__":
    main()