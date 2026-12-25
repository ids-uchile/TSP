import importlib.metadata
import os
import platform
import time

import platformdirs
import pytest

from TSP import break_even_cache, core

INF = float("inf")
VALID = (5000, 10000, INF)


@pytest.fixture
def measurements(monkeypatch):
    """Replaces the measurement and records how many times it is done"""
    calls = []
    monkeypatch.setattr(core, "measure_parallel_break_even", lambda: calls.append(1) or 10000)
    return calls


def new_process_break_even():
    return core.parallel_break_even.__wrapped__()


@pytest.mark.parametrize("value", [5000, INF])
def test_stored_values_are_loaded(cache_dir, value):
    assert break_even_cache.load(VALID) is None
    break_even_cache.store(value)
    assert break_even_cache.load(VALID) == value
    assert len(list(cache_dir.iterdir())) == 1  # No temporary files left


def test_break_even_is_measured_once_between_processes(measurements):
    assert [new_process_break_even() for _ in range(3)] == [10000] * 3
    assert len(measurements) == 1


@pytest.mark.parametrize("content", ["", "{", "[]", "{}", '{"break_even": 7}', '{"break_even": "a"}', '{"break_even": [1]}'])
def test_corrupt_files_are_measured_again(measurements, content):
    break_even_cache.store(5000)
    break_even_cache.cache_file().write_text(content)
    assert new_process_break_even() == 10000
    assert break_even_cache.load(VALID) == 10000


def test_old_values_are_measured_again(measurements):
    break_even_cache.store(5000)
    old = time.time() - break_even_cache.MAX_AGE_SECONDS - 1
    os.utime(break_even_cache.cache_file(), (old, old))
    assert new_process_break_even() == 10000


def test_unusable_folder_is_ignored(measurements, tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("TSP_CACHE_DIR", str(tmp_path / "file" / "cache"))
    assert new_process_break_even() == 10000


def test_failed_write_leaves_no_files(cache_dir, monkeypatch):
    def fail(*args):
        raise OSError
    monkeypatch.setattr(os, "replace", fail)
    break_even_cache.store(5000)
    assert list(cache_dir.iterdir()) == []


def test_empty_variable_disables_the_cache(measurements, monkeypatch):
    monkeypatch.setenv("TSP_CACHE_DIR", "")
    assert break_even_cache.cache_file() is None
    assert [new_process_break_even() for _ in range(2)] == [10000] * 2
    assert len(measurements) == 2


def test_cache_is_not_used_if_the_package_is_not_installed(measurements, monkeypatch):
    def fail(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(break_even_cache, "version", fail)
    assert new_process_break_even() == 10000


def test_default_folder_is_the_one_of_the_user(monkeypatch):
    monkeypatch.delenv("TSP_CACHE_DIR")
    assert str(break_even_cache.cache_file().parent) == platformdirs.user_cache_dir("tsp-mi", appauthor=False)


def test_every_machine_has_its_own_file(monkeypatch):
    here = break_even_cache.cache_file()
    monkeypatch.setattr(platform, "node", lambda: "another machine")
    assert break_even_cache.cache_file() != here
