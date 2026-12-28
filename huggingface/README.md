# Hugging Face transformers reference

This module produces reference data whose source of truth is the model code of
[transformers](https://github.com/huggingface/transformers): layers PyTorch itself does not have.

It is a separate module, because current `transformers` versions need a newer PyTorch than the one
the suites of the `pytorch` module are pinned to. Apart from that it works the same: suites are
`src/TS-<NNN>/UC-<MMM>.py`, `gt src results` runs them, and the files follow
[`CONTRACT.md`](../CONTRACT.md).

The suites of this module are numbered from `TS-201`, so that a suite number names one suite in
the whole repository.

## Run with Docker

```bash
cd huggingface
docker build -t skainet-ground-truth-huggingface .
docker run --rm -v "$(pwd)/src:/app/src" -v "$(pwd)/results:/app/results" skainet-ground-truth-huggingface
```

## Run locally

Needs Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
cd huggingface
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
uv pip install --override overrides.txt -r requirements.txt
.venv/bin/gt src results
```

## Test suites

- TS-201: Qwen 3.5 layers
  - Covers: partial rotary embedding, gated attention and Gated DeltaNet, with equal and with
    grouped heads, in one call and in two calls with carried state
- [TS-202](src/TS-202/README.md) covers LiquidAI d1-2B causal window boundaries and
  direct question isolation in packed full attention.
