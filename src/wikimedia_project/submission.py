from __future__ import annotations

import argparse

import pandas as pd

from wikimedia_project.config import ProjectConfig


def run_submission(config_path: str) -> None:
    cfg = ProjectConfig.from_yaml(config_path)
    image_id_col = str(cfg.columns.get("image_id", "image_id"))
    identifier = str(cfg.submission.get("identifier", "my_identifier"))

    preds_path = cfg.resolve_path("predictions_output")
    if not preds_path.exists():
        raise FileNotFoundError(
            "Prediction file is missing. Run predict first to create reports/test_predictions.csv"
        )

    preds = pd.read_csv(preds_path)
    if "pred_label" not in preds.columns:
        raise ValueError("Prediction file must include a 'pred_label' column.")

    if image_id_col in preds.columns:
        preds = preds.sort_values(image_id_col)

    labels = preds["pred_label"].astype(int)
    if not labels.isin([0, 1]).all():
        raise ValueError("Submission labels must be binary 0/1 values.")

    submission_path = cfg.resolve_path("submission_output")
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [identifier, *labels.astype(str).tolist()]
    submission_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create submission TXT from predictions.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_submission(args.config)
    print("Submission file created.")


if __name__ == "__main__":
    main()
