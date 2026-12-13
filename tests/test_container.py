"""Docker is not installed on the build laptop (GitHub builds the image: .github/workflows/container.yml).
These quick local checks catch the mistakes that usually break a build: a COPY of a file that does not exist, an unpinned package, a wrong start command."""
import re

from src.common.paths import ROOT

BUILT_BY_SETUP = ("data/", "models/")          # trained files: not in git, made by setup/setup-all.sh


def dockerfile_lines():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    return [line.strip() for line in text.replace("\\\n", " ").splitlines() if line.strip() and not line.startswith("#")]


def test_every_copied_file_exists():
    copies = [line.split()[1:] for line in dockerfile_lines() if line.startswith("COPY") and "--from" not in line]
    assert copies
    for *sources, _dest in copies:
        for source in sources:
            if source.startswith(BUILT_BY_SETUP):
                continue
            assert list(ROOT.glob(source.rstrip("/") + ("/*" if source.endswith("/") else ""))), f"Dockerfile copies {source}, which is missing"


def test_built_files_are_produced_by_the_training_scripts():
    """The three model files named in the Dockerfile must be written by some script."""
    code = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    for name in ("autocomplete.pt", "distilbert_sentiment", "store.db"):
        assert name in code, f"no code writes {name}"
    assert "_lightgbm.joblib" in code and "recommender.joblib" in code and "bgnbd.joblib" in code


def test_api_requirements_are_pinned_and_the_start_command_points_at_the_app():
    lines = [x.strip() for x in (ROOT / "requirements-api.txt").read_text(encoding="utf-8").splitlines()
             if x.strip() and not x.startswith("#")]
    assert lines and all("==" in x for x in lines), "unpinned package in requirements-api.txt"
    cmd = next(line for line in dockerfile_lines() if line.startswith("CMD"))
    module = re.search(r'"(src\.[\w.]+):(\w+)"', cmd)
    assert module and (ROOT / (module.group(1).replace(".", "/") + ".py")).exists()
    assert f"{module.group(2)} = " in (ROOT / (module.group(1).replace(".", "/") + ".py")).read_text(encoding="utf-8")


def test_the_image_does_not_run_as_root_or_hold_secrets():
    text = "\n".join(dockerfile_lines())
    assert "USER app" in text
    assert ".env" not in text and "KEY" not in text.replace("API_KEY", "")
