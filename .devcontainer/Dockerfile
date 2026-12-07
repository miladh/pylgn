FROM mcr.microsoft.com/devcontainers/python:3.12

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt pytest ipython \
    && rm /tmp/requirements.txt

# Mount point must exist and be owned by vscode, or Docker creates it as root
RUN mkdir -p /home/vscode/.claude && chown vscode:vscode /home/vscode/.claude