# Agent container for pred_agent.py: the same base image Harbor's LongBench v2
# adapter uses for the task environment (python:3.12-slim) with Claude Code
# installed exactly the way Harbor's `claude-code` agent installs it
# (apt nodejs/npm/procps + the official bootstrap installer).
#   docker build --build-arg CLAUDE_CODE_VERSION=2.1.333 -t longbench-v2-claude-code:2.1.333 agent/
FROM python:3.12-slim
ARG CLAUDE_CODE_VERSION=latest
RUN apt-get update && apt-get install -y --no-install-recommends curl nodejs npm procps ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- "${CLAUDE_CODE_VERSION}"
ENV PATH="/root/.local/bin:${PATH}"
RUN claude --version
WORKDIR /app
