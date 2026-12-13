"""Amazon's ready-made AI services next to our own models: Comprehend, Translate, Polly, Textract, Rekognition,
Transcribe (and Bedrock, which is a model provider in src/shoppilot/llm.py).

Nothing here calls AWS unless you pass --run AND set ALLOW_PAID_SERVICES=yes, because every call costs money.
  setup/py.sh -m src.shipit.aws_ai            # shows what would be sent
  setup/py.sh -m src.shipit.aws_ai --run      # needs `aws configure` done by you
Tested only against AWS's request/response definitions (botocore Stubber), NOT against the live services.
"""
import argparse

# list price per unit when this was written; check the AWS pricing pages before relying on it
COMPREHEND_USD_PER_UNIT = 0.0001      # 1 unit = 100 characters, at least 3 units per request


def comprehend_cost(texts) -> float:
    return sum(max(3, -(-len(t) // 100)) for t in texts) * COMPREHEND_USD_PER_UNIT


def comprehend_sentiment(client, text: str) -> str:
    """Our labels are only positive or negative, so take whichever of those two scores higher."""
    scores = client.detect_sentiment(Text=text[:4500], LanguageCode="en")["SentimentScore"]
    return "positive" if scores["Positive"] >= scores["Negative"] else "negative"


def compare_sentiment(client, texts, labels, ours) -> dict:
    """ours: function text -> 'positive' | 'negative'. Both are scored on the same texts."""
    theirs = [comprehend_sentiment(client, t) for t in texts]
    mine = [ours(t) for t in texts]
    n = len(texts)
    return {"reviews": n, "our_accuracy": sum(a == b for a, b in zip(mine, labels)) / n,
            "comprehend_accuracy": sum(a == b for a, b in zip(theirs, labels)) / n,
            "agree": sum(a == b for a, b in zip(mine, theirs)) / n,
            "comprehend_estimated_usd": round(comprehend_cost(texts), 4)}


def translate(client, text: str, target: str = "fr") -> str:
    return client.translate_text(Text=text, SourceLanguageCode="en", TargetLanguageCode=target)["TranslatedText"]


def speak(client, text: str, voice: str = "Joanna") -> bytes:
    return client.synthesize_speech(Text=text, OutputFormat="mp3", VoiceId=voice)["AudioStream"].read()


def read_document(client, image: bytes) -> list:
    blocks = client.detect_document_text(Document={"Bytes": image})["Blocks"]
    return [b["Text"] for b in blocks if b["BlockType"] == "LINE"]


def image_labels(client, image: bytes, top: int = 5) -> list:
    labels = client.detect_labels(Image={"Bytes": image}, MaxLabels=top, MinConfidence=50)["Labels"]
    return [(x["Name"], round(x["Confidence"], 1)) for x in labels]


def start_transcription(client, job: str, s3_uri: str, media_format: str = "mp3") -> str:
    out = client.start_transcription_job(TranscriptionJobName=job, Media={"MediaFileUri": s3_uri},
                                         MediaFormat=media_format, LanguageCode="en-US")
    return out["TranscriptionJob"]["TranscriptionJobStatus"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="really call AWS (costs money)")
    ap.add_argument("--reviews", type=int, default=100)
    args = ap.parse_args()
    from src.reviewlens.data import load_sample
    te = load_sample()
    te = te[te["split"] == "test"].head(args.reviews)
    texts = list(te["text"])
    labels = ["positive" if y == 1 else "negative" for y in te["label"]]
    if not args.run:
        print(f"Would send {len(texts)} reviews to Comprehend (about {comprehend_cost(texts):.4f} USD) and compare "
              "with our DistilBERT; then try Translate and Polly on one sentence. Add --run to do it.")
        return
    from src.shoppilot.llm import load_env, paid_allowed
    load_env()
    if not paid_allowed():
        raise SystemExit("Not run: this costs money. Set ALLOW_PAID_SERVICES=yes only if you accept the bill.")
    import boto3

    from src.common.report import save_json
    from src.reviewlens.serving import sentiment
    out = compare_sentiment(boto3.client("comprehend"), texts, labels, lambda t: sentiment(t)["label"])
    out["translate_fr"] = translate(boto3.client("translate"), "Your order has been dispatched.")
    audio = speak(boto3.client("polly"), "Your order has been dispatched.")
    out["polly_mp3_bytes"] = len(audio)
    save_json("shipit", "aws_ai", out)
    print(out)


if __name__ == "__main__":
    main()
