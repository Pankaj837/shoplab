"""Does an answer state the fact a help page gives? Used by the chat check in eval_agent and by the tests, and it needs
no model, so the stored answers can be scored again. Standard library only.

Each message lists a few key phrases taken from its help page ("tracking number", not just "tracking"). The answer must
contain one of them as whole words: "hand" does not match "handle", and "15" does not match "15.99".
"""
import re


def _plain(text: str) -> str:
    return " ".join(text.lower().replace("\u2019", "'").split())


def has_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![0-9a-z])(?<![0-9]\.){re.escape(_plain(phrase))}(?![0-9a-z])(?!\.[0-9])", _plain(text)) is not None


def has_key_fact(answer: str, key_phrases) -> bool:
    return any(has_phrase(answer, p) for p in key_phrases)


def rescore(questions: dict, report: dict, questions_sha256: str) -> dict:
    """Scores the answers stored in a chat report again with the key phrases in `questions` (no model needed). Only the
    key phrases may differ: every stored message must be the same message, in the same order."""
    asked = [q["question"] for q in questions["on_the_pages"]]
    for name in ("without the rule", "with the rule"):
        block = report[name]
        assert [r["question"] for r in block["rows"]] == asked, "the messages changed: run the model again"
        assert [r["question"] for r in block["not_on_the_pages"]] == questions["not_on_the_pages"], "the messages changed"
        for r, q in zip(block["rows"], questions["on_the_pages"]):
            r["has_key_fact"] = has_key_fact(r["answer"], q["any_of"])
        block["key_fact_rate"] = sum(r["has_key_fact"] for r in block["rows"]) / len(block["rows"])
    if report["questions_sha256"] != questions_sha256:
        report.setdefault("answers_from_questions_sha256", report["questions_sha256"])
        report["questions_sha256"] = questions_sha256
        report["scored_again"] = ("The answers were written by the model with the earlier question file (same messages, looser "
                                  "key words; its fingerprint is answers_from_questions_sha256). The key words were then made "
                                  "specific and these stored answers scored again without running the model.")
    return report


def main():
    """Run:  setup/py.sh -m src.shoppilot.key_facts      (scores the stored chat answers again)"""
    import hashlib
    import json

    from src.common.paths import REPORT_DIRS, ROOT
    for name, rep in (("chat_practice", "chat_practice_eval"), ("chat_unseen", "chat_eval")):
        raw = (ROOT / "3-shoppilot" / f"{name}.json").read_bytes()
        path = REPORT_DIRS["shoppilot"] / f"{rep}.json"
        report = rescore(json.loads(raw), json.loads(path.read_text(encoding="utf-8")), hashlib.sha256(raw).hexdigest())
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(rep, {k: f"{sum(r['has_key_fact'] for r in report[k]['rows'])} of {len(report[k]['rows'])}"
                    for k in ("without the rule", "with the rule")})


if __name__ == "__main__":
    main()
