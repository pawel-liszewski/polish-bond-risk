"""Finished pages for the tests of the dashboard: two from invented data and the real one."""

from types import SimpleNamespace

import pytest

import invented
from bondrisk import dashboard, pricing
from page_reader import Page


def finished(inputs, folder, html):
    """A page together with its input files, the folder with its tables and the tables it uses."""
    return SimpleNamespace(
        inputs=inputs, portfolio=inputs["portfolio"], folder=folder,
        tables=dashboard.read(folder), html=html, page=Page(html),
    )


def build(inputs, folder):
    dashboard.save(dashboard.calculate(**inputs), folder)
    return finished(inputs, folder, dashboard.build(dashboard.read(folder), inputs["portfolio"]))


@pytest.fixture(scope="session")
def first(tmp_path_factory):
    return build(invented.first_set(), tmp_path_factory.mktemp("first"))


@pytest.fixture(scope="session")
def second(tmp_path_factory):
    return build(invented.second_set(), tmp_path_factory.mktemp("second"))


@pytest.fixture(scope="session")
def real():
    """The page and the tables that the last ``python -m bondrisk.dashboard`` left in output/."""
    path = pricing.OUTPUT_DIR / "dashboard.html"
    if not path.exists():
        pytest.skip("output/dashboard.html is not available here")
    return finished(dashboard.load_inputs(), pricing.OUTPUT_DIR, path.read_text(encoding="utf-8"))


@pytest.fixture(params=["first", "second", "real"])
def built(request):
    """Each of the three pages in turn."""
    return request.getfixturevalue(request.param)
