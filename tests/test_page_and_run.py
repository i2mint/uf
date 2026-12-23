"""The web page's script and names, and running an app."""

import re
import sys
import types

import pytest

from uf import UfApp, mk_rjsf_app
from uf.templates import generate_index_html


def add(x: int, y: int = 1) -> int:
    """Add <b>two</b> numbers"""
    return x + y


def _imports(html):
    return re.findall(r"^\s*import .* from '([^']+)';", html, flags=re.MULTILINE)


def test_the_page_imports_pinned_modules_only():
    html = generate_index_html(UfApp([add]).function_specs)
    assert "<script src=" not in html and "<script crossorigin" not in html
    urls = _imports(html)
    assert len(urls) == 4
    for url in urls:
        assert re.match(r"https://esm\.sh/(@rjsf/)?[\w-]+@\d+\.\d+\.\d+\b", url), url
    # two copies of react on one page break its hooks
    react, *others = urls
    assert react.endswith("/react@18.3.1")
    assert all("deps=react@18.3.1," in url for url in others)


def test_what_functions_say_is_text_in_the_page():
    specs = {"it's": {"description": "a <b> & c"}}
    html = generate_index_html(specs, page_title="R & D")
    assert 'data-name="it&#x27;s"' in html
    assert "a &lt;b&gt; &amp; c" in html
    assert "<h1>R &amp; D</h1>" in html
    assert "innerHTML" not in html  # (results come through the script)


def test_the_page_calls_the_api_beside_it_unless_told_where():
    html = generate_index_html({})
    assert "fetch(`api/functions/${" in html and "fetch(`${" in html
    html = generate_index_html({}, base_url="/v1")
    assert "fetch(`/v1/api/functions/${" in html and "fetch(`/v1/${" in html


def test_run_serves_the_app_with_uvicorn(monkeypatch):
    calls = []
    uvicorn = types.SimpleNamespace(
        run=lambda app, **kwargs: calls.append((app, kwargs))
    )
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    app = UfApp([add])
    app.run(port=8123, log_level="warning")
    expected = {"host": "localhost", "port": 8123, "log_level": "warning"}
    assert calls == [(app.app, expected)]


def test_run_uses_the_run_method_of_an_app_that_has_one():
    calls = []
    app = UfApp([add])
    app.app.run = lambda **kwargs: calls.append(kwargs)
    app.run(debug=True)
    assert calls == [{"host": "localhost", "port": 8080, "debug": True}]


def test_the_app_and_its_page_are_served():
    testclient = pytest.importorskip("fastapi.testclient")
    client = testclient.TestClient(mk_rjsf_app([add], page_title="Sums"))
    page = client.get("/")
    assert page.status_code == 200 and "<title>Sums</title>" in page.text
    assert client.post("/add", json={"x": 2}).json() == 3
