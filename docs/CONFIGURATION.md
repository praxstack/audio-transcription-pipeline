# Configuration

The pipeline reads credentials from the environment and two optional YAML files. **No
configuration is required to install**; credentials are only needed for the stages that call
external services.

## Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `AWS_BEARER_TOKEN_BEDROCK` | `humanize`, `translate` | Bedrock bearer token (or use `AWS_PROFILE` / the standard AWS credential chain). |
| `AWS_REGION` / `AWS_DEFAULT_REGION` | `humanize`, `translate` | Bedrock region. |
| `HF_TOKEN` | `diarize` | HuggingFace token to download the pyannote model. Passed explicitly via `--hf-token`. |

These are read at runtime. **None are stored or committed** — see [SECURITY.md](../SECURITY.md).

## `speakers.yaml` (optional)

Maps diarization labels to human-readable names. Supports a project-level default and a
per-output override (the override wins per key).

```yaml
# speakers.yaml
SPEAKER_00: Alex
SPEAKER_01: Jordan
```

## `spell_corrections.yaml` (optional)

Domain spelling fixes applied during `humanize` (per-key override semantics — a per-output
file overrides the project default for matching keys).

```yaml
# spell_corrections.yaml
"kubernetis": "Kubernetes"
"post gres": "Postgres"
```

## Chunk window size

`atp chunk` accepts `--seconds` (default `60`). Smaller windows increase parallelism and
reduce per-call latency at the cost of more Bedrock calls; larger windows give the
script-repair model more context per call.
