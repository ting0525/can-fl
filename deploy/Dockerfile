# One image for the server and for the cars, CPU only (module 5.2).
#
#     docker build -f deploy/Dockerfile -t can-fl:<commit> <exported commit>
#
# The folder must be an exported commit (git archive) with its number in the file .commit.
# No ROAD data and no weights in here: they are mounted when a program starts. Every program uses
# one thread, because the number of threads changes the last digit of the weights. The scripts are
# for the comparison with the simulation in the same image (docs/steps/5.2-1-k8s-run.md).
FROM python:3.11-slim-bookworm
RUN pip install --no-cache-dir uv==0.13.4
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-default-groups --group cpu && uv cache clean
COPY src ./src
COPY scripts ./scripts
COPY .commit ./.commit
# USER: the Pods run as a number without a name, and torch asks for the name.
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src:/app/scripts PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/tmp USER=can-fl
