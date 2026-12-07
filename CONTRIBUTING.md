# Contributing to pyLGN

## Set up

The repo has a [devcontainer](.devcontainer) with everything set up. Without it, install [uv](https://docs.astral.sh/uv/) and run:

    uv sync              # create .venv with pylgn and the dev tools

## Check your changes

CI runs these on every pull request:

    uv run pytest        # run the tests
    uv run ruff check    # lint; add --fix to apply the safe fixes
    uv run ruff format   # format the code
    uv run ty check      # check the types

To see which lines the tests don't reach:

    uv run coverage run -m pytest
    uv run coverage report

## Build the docs

Build the docs into `docs/build/html`, then run the code examples in them:

    uv run --group docs sphinx-build -W -b html docs/source docs/build/html
    uv run --group docs sphinx-build -W -b doctest docs/source docs/build/doctest

## Release

To release, raise `version` in `pyproject.toml` in a PR. Versions follow
[Semantic Versioning](https://semver.org):

- the patch number (0.93.**1**) for bug fixes;
- the minor number (0.**94**.0) for new features and, while the major number is 0,
  for changes that break existing code;
- the major number (**1**.0.0) once the API is stable. From then on, changes that
  break existing code raise the major number.

When the PR is merged into `main`, the [release workflow](.github/workflows/release.yml)
tests the built packages, tags the commit, creates a GitHub Release and publishes to PyPI.
