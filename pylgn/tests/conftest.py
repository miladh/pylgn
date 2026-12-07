"""Registers the test marks here, not in pyproject.toml.

The tests ship inside the package, so they also run where pyproject.toml isn't
present, such as after ``pip install cinpla-pylgn``:

    python -m pytest --pyargs pylgn.tests
"""

MARKS = {
    "core": "builds and runs a network end to end through the core API",
    "network": "full-network responses checked against stored reference values",
    "system": "responses checked against analytical solutions",
}


def pytest_configure(config):
    for name, description in MARKS.items():
        config.addinivalue_line("markers", f"{name}: {description}")
