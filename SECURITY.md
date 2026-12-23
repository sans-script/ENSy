# Security policy

## Supported versions

Only the latest commit of the `production` branch is maintained.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub: **Security** tab of this repository, then **Report a
vulnerability** (private vulnerability reporting). Include the affected file or
endpoint, the steps to reproduce and the impact you expect. You should receive
a first answer within 7 days.

## Scope and design notes

- ENSy is a research tool meant to run locally. The FastAPI server
  (`app.py`) binds to `127.0.0.1` by default and has no authentication; do not
  expose it on a public network.
- The import endpoint (`POST /api/import/projector`) parses user-supplied TSV
  and JSON in memory and limits a dataset to 3,000 points.
- Access tokens (for example `HF_TOKEN` for gated models) are read from the
  environment or from the Hugging Face cache and must never be committed. The
  repository has GitHub secret scanning with push protection enabled.
- Dependencies are pinned (`requirements.txt`, `package-lock.json`);
  Dependabot security alerts and updates are enabled.
