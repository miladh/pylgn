FROM mcr.microsoft.com/devcontainers/python:3.14

# uv builds the project environment (.venv) from pyproject.toml and uv.lock
RUN pip install --no-cache-dir uv==0.13.13

# Mount point must exist and be owned by vscode, or Docker creates it as root
RUN mkdir -p /home/vscode/.claude && chown vscode:vscode /home/vscode/.claude