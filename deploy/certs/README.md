# Extra root CAs

If something on your machine intercepts TLS (a corporate proxy, or antivirus
"web shield" scanning such as Norton, Avast or Kaspersky), `docker compose up
--build` fails with `CERTIFICATE_VERIFY_FAILED` while pip installs packages,
and the Ollama container cannot pull its model.

Put that proxy's root certificate here as a PEM file ending in `.crt`. The
Sluice image adds it to its trust store, and the Ollama container reads it
from this folder. Files here other than this README are git-ignored.

On Windows, export it from the certificate store (replace the subject match):

```powershell
$c = Get-ChildItem Cert:\LocalMachine\Root | Where-Object Subject -like '*Norton*' | Select-Object -First 1
"-----BEGIN CERTIFICATE-----`n" + [Convert]::ToBase64String($c.RawData, 'InsertLineBreaks') + "`n-----END CERTIFICATE-----" |
  Set-Content -Encoding ascii deploy\certs\local-root.crt
```
