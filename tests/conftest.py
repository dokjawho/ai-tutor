"""Tests run without Ollama: FAKE_MODELS replaces the models, and data goes to a temp folder."""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["FAKE_MODELS"] = "1"
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["MIN_SIM"] = "0.3"  # the fake embeddings have a different score range
os.environ["IMG_MIN_SIM"] = "0.3"

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app

BELL = "The school bell is struck by a hammer and starts to vibrate. The vibration produces sound in the air. "
MOON = "The moon goes around the earth in about twenty seven days. Its gravity causes ocean tides. "


def make_pdf(text):
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_textbox((50, 50, 280, 780), text)
    return doc.tobytes()


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def upload(client):
    def _upload(data, name="chapter.pdf"):
        return client.post("/upload", files={"file": (name, data, "application/pdf")})

    return _upload


@pytest.fixture
def topic(upload):
    return upload(make_pdf(BELL * 4)).json()["topicId"]
