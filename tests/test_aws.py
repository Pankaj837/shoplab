"""The AWS code, checked without an AWS account: botocore's Stubber validates every request and response
against Amazon's own API definitions, and the Glue and SageMaker scripts run on local folders."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from src.common.paths import ROOT
from src.shipit import aws_ai
from src.shipit.fairness import group_report


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def client(service):
    import boto3
    from botocore.stub import Stubber
    c = boto3.client(service, region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    return c, Stubber(c)


def test_comprehend_comparison():
    c, stub = client("comprehend")
    for pos, neg in ((0.9, 0.05), (0.2, 0.7)):
        stub.add_response("detect_sentiment",
                          {"Sentiment": "MIXED", "SentimentScore": {"Positive": pos, "Negative": neg, "Neutral": 0.0, "Mixed": 0.05}},
                          {"Text": "good" if pos > neg else "bad", "LanguageCode": "en"})
    with stub:
        out = aws_ai.compare_sentiment(c, ["good", "bad"], ["positive", "negative"], lambda t: "positive")
    assert out["comprehend_accuracy"] == 1.0 and out["our_accuracy"] == 0.5 and out["comprehend_estimated_usd"] == 0.0006


def test_translate_textract_rekognition_transcribe_requests_are_valid():
    c, stub = client("translate")
    stub.add_response("translate_text", {"TranslatedText": "Bonjour", "SourceLanguageCode": "en", "TargetLanguageCode": "fr"},
                      {"Text": "Hello", "SourceLanguageCode": "en", "TargetLanguageCode": "fr"})
    with stub:
        assert aws_ai.translate(c, "Hello") == "Bonjour"
    c, stub = client("textract")
    stub.add_response("detect_document_text", {"Blocks": [{"BlockType": "PAGE"}, {"BlockType": "LINE", "Text": "Invoice 1"}]},
                      {"Document": {"Bytes": b"img"}})
    with stub:
        assert aws_ai.read_document(c, b"img") == ["Invoice 1"]
    c, stub = client("rekognition")
    stub.add_response("detect_labels", {"Labels": [{"Name": "Shoe", "Confidence": 98.76}]},
                      {"Image": {"Bytes": b"img"}, "MaxLabels": 5, "MinConfidence": 50})
    with stub:
        assert aws_ai.image_labels(c, b"img") == [("Shoe", 98.8)]
    c, stub = client("transcribe")
    stub.add_response("start_transcription_job", {"TranscriptionJob": {"TranscriptionJobStatus": "IN_PROGRESS"}},
                      {"TranscriptionJobName": "j1", "Media": {"MediaFileUri": "s3://b/a.mp3"}, "MediaFormat": "mp3",
                       "LanguageCode": "en-US"})
    with stub:
        assert aws_ai.start_transcription(c, "j1", "s3://b/a.mp3") == "IN_PROGRESS"


def tiny_workbook(path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        customer = int(rng.integers(1, 31))
        day = pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(rng.integers(0, 600)))
        rows.append({"Invoice": str(500000 + i), "StockCode": "85123", "Description": "HEART HOLDER", "Quantity": 2,
                     "InvoiceDate": day, "Price": 2.5, "Customer ID": customer, "Country": "United Kingdom"})
    pd.DataFrame(rows).to_excel(path, index=False)


def test_glue_job_then_sagemaker_script_run_end_to_end_on_local_folders(tmp_path):
    job = load("infra/glue/clean_job.py", "clean_job")
    tiny_workbook(tmp_path / "raw.xlsx")
    stats = job.run(str(tmp_path / "raw.xlsx"), str(tmp_path / "out"),
                    cutoffs={"train": [pd.Timestamp("2010-09-01"), pd.Timestamp("2010-12-01")],
                             "validation": [pd.Timestamp("2011-03-01")]})
    assert stats["sales_rows"] > 0 and stats["feature_rows"]["train"] > 0
    assert (tmp_path / "out" / "clean" / "sales.parquet").exists()

    train = load("infra/sagemaker/train.py", "sm_train")
    metrics = train.train(tmp_path / "out" / "features" / "train", tmp_path / "out" / "features" / "validation",
                          tmp_path / "model", max_iter=20)
    assert 0 <= metrics["validation_auc"] <= 1 and metrics["features"] == 19      # no ids and no future columns
    bundle = train.model_fn(tmp_path / "model")
    assert 0 <= train.predict_fn([[1.0] * 19], bundle)[0] <= 1


def test_split_s3_address():
    job = load("infra/glue/clean_job.py", "clean_job2")
    assert job.split_s3("s3://my-bucket/raw/file.xlsx") == ("my-bucket", "raw/file.xlsx")


def test_fairness_table():
    y = [1, 0, 1, 0, 1, 0, 0, 0, 0, 0]
    score = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    first = np.arange(10) < 5
    rows = group_report(y, score, {"a": first, "b": ~first})
    assert rows[0]["share_flagged"] == 0.4 and rows[0]["right_when_flagged"] == 0.5 and rows[1]["share_flagged"] == 0.0


@pytest.mark.parametrize("name", ["infra/data.yaml", ".github/workflows/deploy.yml"])
def test_files_exist_and_deploy_is_manual_only(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert text.strip()
    if name.endswith("deploy.yml"):
        assert "workflow_dispatch" in text and "\n  push:" not in text
