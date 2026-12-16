FROM python:3.12-slim
WORKDIR /app
# Optional extra root CAs (corporate proxy, antivirus TLS scanning). Drop
# PEM files named *.crt into deploy/certs/; see deploy/certs/README.md.
COPY deploy/certs/ /usr/local/share/ca-certificates/sluice/
RUN update-ca-certificates
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt
COPY pyproject.toml README.md ./
COPY sluice ./sluice
RUN pip install --no-cache-dir ".[gateway]"
ENV SLUICE_CONFIG=/etc/sluice/sluice.yaml
EXPOSE 8080
CMD ["python", "-m", "sluice.proxy"]
