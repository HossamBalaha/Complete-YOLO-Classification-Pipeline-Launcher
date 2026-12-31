# Security Policy

## Supported versions

| Version                    | Supported |
|----------------------------|-----------|
| 2027-01-01 (this delivery) | yes       |
| earlier                    | no        |

## Reporting a vulnerability

Report privately via GitHub's "Report a vulnerability" on this repository, or email the author (hmbala01@louisville.edu)
with reproduction details. Please do not open public issues for vulnerabilities.

## The security contract

| Property               | The code's behavior                                                                                                  |
|------------------------|----------------------------------------------------------------------------------------------------------------------|
| Secrets                | None required; `.env` is gitignored, `.env.example` documents that no secrets are needed                             |
| Network egress         | Ultralytics checkpoint download on first use only; no telemetry                                                      |
| Input handling         | Dataset paths and CLI arguments; the launcher validates paths and model identifiers before use                       |
| Destructive operations | `--clean` removes only the configured project and prepared-dataset directories, named in the console before deletion |
| Public site            | Static HTML with no scripts beyond the theme toggle; no CSP exceptions needed beyond the same-origin assets          |

## Hardening for your fork

Keep `.gitignore` intact (it excludes `*.pt`, `.env`, `__pycache__`); run the CI gates (`compileall`, `VerifyConfig.py`,
`CheckRepo.py`) before publishing branches.
