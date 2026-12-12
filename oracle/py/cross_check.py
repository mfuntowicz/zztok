#!/usr/bin/env python3
"""Re-encode every golden input with the Python tokenizers release and diff it."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("cross-check.json"),
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    model_path = root / "models/qwen35-4b/tokenizer.json"
    golden = root / "tests/fixtures/golden"
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    expected_sha256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    if model_sha256 != expected_sha256:
        raise RuntimeError(f"model digest mismatch: {model_sha256}")

    tokenizer = Tokenizer.from_file(str(model_path))
    category_counts: Counter[str] = Counter()
    mismatch_counts: Counter[str] = Counter()
    mismatches: list[dict[str, object]] = []
    max_examples = 20

    for path in sorted(golden.glob("*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                record = json.loads(line)
                input_bytes = bytes.fromhex(record["input_hex"])
                text = input_bytes.decode("utf-8")
                expected_ids = record["ids"]
                if text and not expected_ids:
                    raise RuntimeError(f"{path.name}:{line_number}: non-empty input has no ids")

                actual_ids = list(tokenizer.encode(text, add_special_tokens=False).ids)
                actual_decoded = tokenizer.decode(actual_ids, skip_special_tokens=False)
                id_mismatch = actual_ids != expected_ids
                decode_mismatch = actual_decoded.encode("utf-8").hex() != record["decoded_hex"]
                category_counts[path.name] += 1
                if id_mismatch or decode_mismatch:
                    mismatch_counts[path.name] += 1
                    if len(mismatches) < max_examples:
                        mismatches.append(
                            {
                                "file": path.name,
                                "line": line_number,
                                "note": record["note"],
                                "input_hex": record["input_hex"],
                                "expected_ids": expected_ids,
                                "actual_ids": actual_ids,
                                "expected_decoded_hex": record["decoded_hex"],
                                "actual_decoded_hex": actual_decoded.encode("utf-8").hex(),
                            }
                        )
        print(f"{path.name}: records={category_counts[path.name]} mismatches={mismatch_counts[path.name]}")

    report = {
        "python_tokenizers_version": tokenizers.__version__,
        "reference_version": "0.23.1",
        "model_sha256": model_sha256,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "records": sum(category_counts.values()),
        "mismatches": sum(mismatch_counts.values()),
        "per_category": {
            name: {"records": category_counts[name], "mismatches": mismatch_counts[name]}
            for name in sorted(category_counts)
        },
        "examples": mismatches,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"tokenizers={tokenizers.__version__} records={report['records']} mismatches={report['mismatches']}")
    return int(bool(mismatch_counts))


if __name__ == "__main__":
    raise SystemExit(main())
