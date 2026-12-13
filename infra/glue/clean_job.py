"""AWS Glue (Python shell) job: raw workbook in S3 -> cleaned tables -> customer features -> S3.

It reuses the project's own cleaning and feature code, so the cloud and the laptop cannot disagree.
Upload the `src` folder as a zip and pass it with --extra-py-files.
Arguments:  --input s3://bucket/raw/online_retail_II.xlsx  --output s3://bucket/processed
Local paths work too, which is how it is tested (tests/test_aws.py). NOT YET RUN ON AWS.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("GP_DATA_DIR", str(Path(tempfile.gettempdir()) / "gp-data"))       # Glue: only /tmp is writable
os.environ.setdefault("GP_MODELS_DIR", str(Path(tempfile.gettempdir()) / "gp-models"))

from src.storebrain.data import TEST_CUTOFFS, TRAIN_CUTOFFS, VAL_CUTOFFS, snapshot  # noqa: E402
from src.storebrain.load_data import clean, read_raw  # noqa: E402


def split_s3(url: str):
    bucket, _, key = url[len("s3://"):].partition("/")
    return bucket, key


def fetch(source: str, folder: Path) -> Path:
    if not source.startswith("s3://"):
        return Path(source)
    import boto3
    bucket, key = split_s3(source)
    target = folder / Path(key).name
    boto3.client("s3").download_file(bucket, key, str(target))
    return target


def publish(file: Path, destination: str, name: str):
    if destination.startswith("s3://"):
        import boto3
        bucket, prefix = split_s3(destination)
        boto3.client("s3").upload_file(str(file), bucket, f"{prefix.rstrip('/')}/{name}")
    else:
        out = Path(destination) / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(file.read_bytes())


def run(source: str, destination: str, cutoffs=None) -> dict:
    cutoffs = cutoffs or {"train": TRAIN_CUTOFFS, "validation": VAL_CUTOFFS, "test": TEST_CUTOFFS}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tables, stats = clean(read_raw(fetch(source, folder)))
        import pandas as pd
        features = {name: pd.concat([snapshot(tables["sales"], tables["returns"], c) for c in dates], ignore_index=True)
                    for name, dates in cutoffs.items()}
        for name, frame in tables.items():
            frame.to_parquet(folder / f"{name}.parquet", index=False)
            publish(folder / f"{name}.parquet", destination, f"clean/{name}.parquet")
        for name, frame in features.items():
            frame.to_parquet(folder / f"features_{name}.parquet", index=False)
            publish(folder / f"features_{name}.parquet", destination, f"features/{name}/{name}.parquet")
        stats["feature_rows"] = {name: len(frame) for name, frame in features.items()}
        report = folder / "cleaning_stats.json"
        report.write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
        publish(report, destination, "cleaning_stats.json")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args, _ = ap.parse_known_args()                      # Glue adds its own arguments
    print(json.dumps(run(args.input, args.output), indent=2, default=str))


if __name__ == "__main__":
    main()
