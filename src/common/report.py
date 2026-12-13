"""Tiny helpers so every step saves charts and numbers the same way."""
import json

from src.common.paths import REPORT_DIRS

try:                                      # the API container has no charting library and draws nothing
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
except ModuleNotFoundError:
    plt = None


def save_fig(project, name, fig=None):
    fig = fig or plt.gcf()
    path = REPORT_DIRS[project] / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _clean(o):
    """Make numpy / pandas values JSON friendly."""
    import numpy as np
    import pandas as pd
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, pd.DataFrame):
        return _clean(o.to_dict(orient="records"))
    return o


def save_json(project, name, data):
    path = REPORT_DIRS[project] / f"{name}.json"
    path.write_text(json.dumps(_clean(data), indent=2), encoding="utf-8")
    return path


def load_json(project, name):
    return json.loads((REPORT_DIRS[project] / f"{name}.json").read_text(encoding="utf-8"))
