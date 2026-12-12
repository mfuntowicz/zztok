# Secondary Python cross-check

Status: **measured successfully** on 2026-12-12. No source build was needed.
Python 3.15.2 installed `tokenizers 0.23.2` from the
`tokenizers-0.23.2-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl`
wheel (the abi3 wheel supports CPython 3.15). The primary reference remains the
separately pinned Rust `tokenizers 0.23.1` oracle.

Exact setup and check commands, run from the repository root:

```text
python3 -m venv oracle/py/.venv
oracle/py/.venv/bin/python -m pip install --upgrade pip
oracle/py/.venv/bin/python -m pip install -r oracle/py/requirements.txt
oracle/py/.venv/bin/python oracle/py/cross_check.py
```

The installed pip version was 26.3.1. `requirements.txt` pins the current
release used for the check, 0.23.2. The script verifies the model SHA-256,
strictly decodes each `input_hex` as UTF-8, re-encodes with
`add_special_tokens=false`, compares the full id sequence, and compares the
UTF-8 bytes of `decode(ids, skip_special_tokens=false)` with `decoded_hex`.

Measured result:

- 6,433 records checked across all six categories.
- 0 id mismatches and 0 decoded-output mismatches.
- Per category: core_grammar 1,314; unicode 39; added_tokens 897;
  pathological 15; vocab_sample 4,000; corpus_sample 168.
- Machine-readable output: `oracle/py/cross-check.json`.

A nonzero exit status means at least one id or decoded-output mismatch. The
JSON report retains up to 20 concrete mismatch examples to keep failures
actionable without producing an unbounded log.
