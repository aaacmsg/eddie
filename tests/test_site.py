"""The landing / docs site: every local link resolves, and the launcher serves it safely."""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from eddie import launch

PAGES = sorted(launch.SITE_DIR.glob("*.html"))


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        for key in ("href", "src", "data-img"):
            if a.get(key):
                self.refs.append(a[key])


def _parse(page: Path) -> _Refs:
    r = _Refs()
    r.feed(page.read_text(encoding="utf-8"))
    return r


def test_pages_exist():
    assert {p.name for p in PAGES} >= {"index.html", "guia.html", "docs.html"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_links_and_anchors_resolve(page):
    parsed = {p.name: _parse(p) for p in PAGES}
    for ref in parsed[page.name].refs:
        if re.match(r"^(https?:|mailto:|data:)", ref):
            continue
        path, _, anchor = ref.partition("#")
        if path:
            target = launch.resolve("/" + path)
            assert target.is_file(), f"{page.name}: {ref} -> {target}"
        if anchor:
            ids = parsed[path].ids if path else parsed[page.name].ids
            assert anchor in ids, f"{page.name}: missing anchor #{anchor} in {path or page.name}"


def test_img_maps_to_docs_and_traversal_is_blocked():
    assert launch.resolve("/img/architecture.jpg") == (launch.IMG_DIR / "architecture.jpg").resolve()
    assert launch.resolve("/assets/site.css") == (launch.SITE_DIR / "assets" / "site.css").resolve()
    for bad in ("/../pyproject.toml", "/img/../../pyproject.toml", "/%2e%2e/pyproject.toml"):
        assert not launch.resolve(bad).is_file(), bad


def test_args():
    a = launch.parse_args(["--no-browser", "--site-port", "9000"])
    assert (a.site_port, a.app_port, a.no_browser) == (9000, 8501, True)


def test_site_server_serves_pages():
    import urllib.request

    server = launch.serve_site("127.0.0.1", 0)
    try:
        port = server.server_address[1]
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "Abrir EDDIE" in html
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/img/screens/01_ingesta.png").status == 200
    finally:
        server.shutdown()
