"""The scripts of a release: the commit and its tag, the check of the archives, the smoke test."""

from __future__ import annotations

import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "release"
INFO = "torchregress-1.2.3.dist-info"
WHEEL = ["torchregress/py.typed", f"{INFO}/METADATA", f"{INFO}/licenses/LICENSE"]
SDIST = ["README.md", "pyproject.toml", "src/torchregress/py.typed"]


@pytest.mark.parametrize(
    ("wheel", "sdist", "tag", "error"),
    [
        (WHEEL, SDIST, "", ""),
        (WHEEL, SDIST, "v1.2.3", ""),
        (WHEEL, SDIST, "v1.2.4", "the tag is v1.2.4, the version 1.2.3"),
        (WHEEL[1:], SDIST, "", "torchregress/py.typed is missing"),
        ([*WHEEL, "tests/test_a.py"], SDIST, "", "tests/test_a.py is not of the package"),
        (WHEEL, [*SDIST, "site/index.html"], "", "site/index.html (0 bytes) does not belong"),
    ],
)
def test_check_dist(wheel: list[str], sdist: list[str], tag: str, error: str, tmp_path: Path):
    check = runpy.run_path(str(SCRIPTS / "check_dist.py"))["check"]
    with zipfile.ZipFile(tmp_path / "torchregress-1.2.3-py3-none-any.whl", "w") as archive:
        for name in wheel:
            archive.writestr(name, "")
    assert "expected one wheel and one sdist" in check(tmp_path)[0]
    with tarfile.open(tmp_path / "torchregress-1.2.3.tar.gz", "w:gz") as archive:
        for name in sdist:
            archive.addfile(tarfile.TarInfo(f"torchregress-1.2.3/{name}"))
    errors = check(tmp_path, tag)
    assert len(errors) == bool(error) and error in "".join(errors)


def test_prepare_release(tmp_path: Path) -> None:
    """In a small repository, with a ``pixi`` that only notes its tasks."""
    repo, ran = tmp_path / "repo", tmp_path / "ran"
    shutil.copytree(SCRIPTS, repo / "scripts" / "release")
    (repo / "pyproject.toml").write_text('version = "1.2.2"\n')
    (tmp_path / "pixi").write_text(f'#!/bin/sh\necho "$*" >> {ran}\n')
    (tmp_path / "pixi").chmod(0o755)
    env = os.environ | {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    env |= {f"GIT_{who}": "a@b.c" for who in ("AUTHOR_NAME", "AUTHOR_EMAIL")}
    env |= {f"GIT_{who}": "a@b.c" for who in ("COMMITTER_NAME", "COMMITTER_EMAIL")}

    def run(command: str) -> tuple[int, str]:
        done = subprocess.run(command.split(), cwd=repo, env=env, capture_output=True, text=True)
        return done.returncode, done.stdout

    for command in ("init", "add .", "commit -m start"):
        assert run(f"git {command}")[0] == 0
    prepare = "scripts/release/prepare_release.sh"
    assert run(f"{prepare} 1.2")[0] == 2
    assert run(f"{prepare} 1.2.3")[0] == 0
    assert (repo / "pyproject.toml").read_text() == 'version = "1.2.3"\n'
    assert run("git describe") == (0, "v1.2.3\n")
    assert run("git status --porcelain") == (0, "")
    assert ran.read_text() == "run ci\nrun build\n"
    assert {"ci", "build"} <= tomllib.loads((ROOT / "pixi.toml").read_text())["tasks"].keys()
    (repo / "pyproject.toml").write_text("")
    assert run(f"{prepare} 1.2.4")[0] == 1


def test_smoke_install_script() -> None:
    command = [sys.executable, str(SCRIPTS / "smoke_install.py")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "workflow: ok" in result.stdout
