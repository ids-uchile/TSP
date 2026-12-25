import pytest


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    """The tests never touch the cache of the user"""
    folder = tmp_path / "cache"
    monkeypatch.setenv("TSP_CACHE_DIR", str(folder))
    return folder
