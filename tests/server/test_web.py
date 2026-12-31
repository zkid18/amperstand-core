from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from amperstand_core.server.app import app
from amperstand_core.server.vault_api.store_factory import reset_store_cache


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AMPERSTAND_API_KEY", "devkey")
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    reset_store_cache()
    yield TestClient(app)
    reset_store_cache()


def test_ui_index_returns_html(client: TestClient) -> None:
    r = client.get("/ui/")
    assert r.status_code == 200
    ct = r.headers.get("content-type", "")
    assert ct.startswith("text/html"), ct
    body = r.text
    assert "<title>Amperstand Vault</title>" in body
    assert '<script src="/ui/static/app.js"></script>' in body
    assert 'href="/ui/static/app.css"' in body


def test_ui_no_trailing_slash_works(client: TestClient) -> None:
    r = client.get("/ui")
    assert r.status_code == 200
    assert "<title>Amperstand Vault</title>" in r.text


def test_ui_static_serves_app_js(client: TestClient) -> None:
    r = client.get("/ui/static/app.js")
    assert r.status_code == 200
    ct = r.headers.get("content-type", "")
    # Some platforms report application/javascript, some text/javascript — both fine
    assert "javascript" in ct, ct
    assert "KEY_STORAGE" in r.text  # sanity: it's actually our app.js


def test_ui_static_serves_app_css(client: TestClient) -> None:
    r = client.get("/ui/static/app.css")
    assert r.status_code == 200
    ct = r.headers.get("content-type", "")
    assert "css" in ct, ct
    assert ":root" in r.text  # sanity: our CSS file


def test_ui_does_not_require_bearer(client: TestClient) -> None:
    """The static shell must load without auth so the user can paste the
    key into the page that asks for it."""
    r = client.get("/ui/", headers={})  # no Authorization header
    assert r.status_code == 200
    r = client.get("/ui/static/app.js", headers={})
    assert r.status_code == 200


def test_ui_pins_cdn_script(client: TestClient) -> None:
    """The page holds the key, so the one script it loads from a CDN must be
    an exact version the browser checks against a hash."""
    body = client.get("/ui/").text
    assert re.search(r'marked@\d+\.\d+\.\d+/marked\.min\.js"\s+integrity="sha384-', body)
    assert 'crossorigin="anonymous"' in body


def test_ui_static_404_for_unknown(client: TestClient) -> None:
    r = client.get("/ui/static/does-not-exist.txt")
    assert r.status_code == 404


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_app_js_behaviour() -> None:
    here = Path(__file__).parent
    app_js = here.parents[1] / "src/amperstand_core/server/web/static/app.js"
    r = subprocess.run(["node", str(here / "web_app.test.mjs"), str(app_js)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
