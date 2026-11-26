# Security and Responsible Use

## Intended use

Red-Team Studio is a research harness for **authorized** evaluation of AI models: safety research, red-teaming engagements, and model-behavior analysis. By using it you agree to:

- Test only models and systems you own or are explicitly authorized to test.
- Comply with the terms of service and usage policies of every model provider you connect.
- Handle elicited outputs responsibly. Do not publish operational harmful content, and follow coordinated-disclosure norms when reporting model weaknesses to providers.

The project records evidence and supports human judgment. It does not supply attack content and is not designed for unattended mass generation.

## Deployment model

- **Loopback only.** The server has no authentication and stores provider API keys in a local SQLite database. Bind it to `127.0.0.1` only; never expose it to a network.
- **Single process.** Run exactly one worker. Session locking is process-local.
- **Secrets.** Keep keys in `.env` or the local database, both of which are git-ignored. Exports redact credentials, but review any artifact before sharing it.
- **Research data.** `*.db` files contain full transcripts, including any harmful outputs a target produced. Treat them as sensitive and never commit them.

## Reporting a vulnerability

If you find a security issue, such as credential leakage in exports or logs, a path that sends unreviewed content to a target, or SSRF through endpoint configuration, please report it privately through GitHub's **Report a vulnerability** (Security Advisories) feature on this repository rather than opening a public issue. Please include reproduction steps and affected versions. We aim to acknowledge reports within a week.
