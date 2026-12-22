---
icon: lucide/package-check
---

# Releasing

Pushing a tag publishes the package. `vX.Y.Z` goes to PyPI; a candidate, `vX.Y.ZrcN`, goes to TestPyPI. GitHub
Actions builds the package, installs the wheel on Linux and macOS with Python 3.12 to 3.14, and publishes it with
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): there is no token to keep.

## Release

1. **GPU.** Run `pixi run -e cuda test-cuda` on a machine with a GPU and commit the report that it writes in
   `reports/cuda/`.
2. **Changelog.** Move the notes under `## [X.Y.Z] - YYYY-MM-DD`, leave `## [Unreleased]` empty, and set the links at the
   end of the file.
3. **Candidate**, for a large release:

    ```bash
    ./scripts/release/prepare_release.sh --version X.Y.Zrc1
    git push origin main && git push origin vX.Y.Zrc1
    ```

    Then install it in a new environment, with its dependencies from PyPI:

    ```bash
    pip install --index-url https://test.pypi.org/simple/ \
        --extra-index-url https://pypi.org/simple/ torchregress==X.Y.Zrc1
    python scripts/release/smoke_install.py
    ```

4. **Release:**

    ```bash
    ./scripts/release/prepare_release.sh --version X.Y.Z   # or: patch, minor, major
    git push origin main && git push origin vX.Y.Z
    ```

5. Look at **Actions → Release**, then at [PyPI](https://pypi.org/project/torchregress/). The push to `main` also
   publishes the documentation of the new version.

`prepare_release.sh` sets the version in `pyproject.toml`, runs `./scripts/ci_local.sh`, builds and checks the
archives, commits and tags. With `--dry-run` it only prints these steps. The tag must match the version of its
commit: the workflow stops otherwise.

## Set up once

| Where | What |
|:--|:--|
| [PyPI](https://pypi.org/manage/project/torchregress/settings/publishing/), and the same on [TestPyPI](https://test.pypi.org/manage/project/torchregress/settings/publishing/) | A GitHub publisher with owner `astroai`, repository `torchregress`, workflow `release.yml`, environment `pypi` (`testpypi` on TestPyPI) |
| GitHub, Settings → Environments | `pypi` and `testpypi`, open to the tags `v*`, with a reviewer for `pypi` |
| GitHub, Settings → Pages | Source: GitHub Actions |

## If it fails

- **Trusted publishing is refused:** the owner, repository, workflow or environment on PyPI differs from the table.
- **The tag does not match the version:** make the commit and the tag together, with `prepare_release.sh`.
- **The archives are refused:** `./scripts/release/build_package.sh` runs the same checks on your machine.
