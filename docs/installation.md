# Installation

TSP needs Python 3.13 or newer. Install it from GitHub with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add git+https://github.com/ids-uchile/TSP
```

or with `pip`:

```bash
pip install git+https://github.com/ids-uchile/TSP
```

The first estimate of every session takes around one second more than the rest, because part of the code is compiled when it is first used.

## Working on the package

```bash
git clone https://github.com/ids-uchile/TSP
cd TSP
uv sync
uv run pytest
```

To build this site in `docs/_build/html`:

```bash
uv run --group docs sphinx-build -W docs docs/_build/html
```

The tutorials are executed when the site is built, and an error in any of them stops the build.
