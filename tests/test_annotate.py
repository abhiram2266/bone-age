import json
import threading
import urllib.error
import urllib.request

import pandas as pd
import pytest

from boneage.annotate import Store, choose, make_server
from boneage.bones import KEYS


@pytest.fixture
def server(tmp_path):
    (tmp_path / "7.png").write_bytes(b"png")
    (tmp_path / "8.png").write_bytes(b"png")
    out = tmp_path / "k.json"
    s = make_server(Store(out, ["7"], tmp_path), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", out
    s.shutdown()


def post(url, rec):
    r = urllib.request.Request(url, json.dumps(rec).encode(), {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(r).status
    except urllib.error.HTTPError as e:
        return e.code


def test_marks_are_saved_and_checked(server):
    url, out = server
    full = {k: [10.5, 20] for k in KEYS}
    assert post(url + "/api/mark/7", {"status": "done", "points": full}) == 200
    assert json.loads(out.read_text())["7"]["points"] == full
    assert post(url + "/api/mark/7", {"status": "done", "points": {}}) == 400
    assert post(url + "/api/mark/7", {"status": "done", "points": {**full, "ulna": [9999, 0]}}) == 400
    assert post(url + "/api/mark/8", {"status": "skipped", "points": {}}) == 404
    assert json.loads(out.read_text())["7"]["points"] == full


def test_guide_marks_every_bone():
    from boneage.bones import GUIDE_POINTS
    assert list(GUIDE_POINTS) == KEYS


def test_choice_is_balanced_and_repeatable():
    d = pd.DataFrame({"id": range(2000), "age": [i % 220 for i in range(2000)], "male": [i // 220 % 2 for i in range(2000)]})
    ids = choose(d, 180)
    assert ids == choose(d, 180) and len(set(ids)) == 180
    assert d[d["id"].astype(str).isin(ids)].groupby((d["age"] // 24).clip(0, 8)).size().min() >= 10
