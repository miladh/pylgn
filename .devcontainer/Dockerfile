FROM mcr.microsoft.com/devcontainers/python:3.15

# uv builds the project environment (.venv) from pyproject.toml and uv.lock.
# Copied from uv's official image, so Dependabot can keep the version current.
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

# Mount point must exist and be owned by vscode, or Docker creates it as root
RUN mkdir -p /home/vscode/.claude && chown vscode:vscode /home/vscode/.claude