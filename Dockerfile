FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY sluice ./sluice
RUN pip install --no-cache-dir ".[gateway]"
ENV SLUICE_CONFIG=/etc/sluice/sluice.yaml
EXPOSE 8080
CMD ["python", "-m", "sluice.proxy"]
