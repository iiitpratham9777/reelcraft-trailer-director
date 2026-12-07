import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synth import make_video  # noqa: E402
from trailer_director.config import Config  # noqa: E402


@pytest.fixture(scope="session")
def demo_video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("src") / "demo.mp4", scenes=8, scene_s=3.0)


@pytest.fixture
def cfg(tmp_path):
    return Config(workdir=tmp_path / "out", target_duration_s=12.0, workers=4, backoff_base_s=0.0)
