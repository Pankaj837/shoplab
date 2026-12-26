"""The StoreBrain demo on the small bundle in this folder: no database, no trained models, no GPU.

Run:  pip install -r demo/requirements.txt   then   streamlit run demo/streamlit_app.py --server.address 127.0.0.1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.storebrain import bundle  # noqa: E402
from src.storebrain.app import page  # noqa: E402

page(bundle, small=True)
