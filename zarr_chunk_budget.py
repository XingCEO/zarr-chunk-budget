"""Estimate chunk read amplification against your actual slice workload."""

import math


def _cost(value, field):
    if type(value) not in (float, int) or value < 0 or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite nonnegative number")
    return value


def _frontier(reports):
    """Scan by increasing requests, retaining strictly cheaper byte costs.

    Equal cost pairs are represented by the lexicographically first chunk shape.
    """
    best_bytes = None
    result = []
    for row in sorted(
        reports,
        key=lambda r: (r["weighted_requests"], r["weighted_fetched_bytes"], r["chunks"]),
    ):
        if best_bytes is None or row["weighted_fetched_bytes"] < best_bytes:
            best_bytes = row["weighted_fetched_bytes"]
            result.append(row["chunks"])
    return result


def analyze(data, *, frontier=False):
    shape = data["shape"]
    item = data["item_bytes"]
    candidates = data["candidates"]
    queries = data["queries"]
    if not isinstance(candidates, list) or not isinstance(queries, list):
        raise ValueError("candidates and queries must be arrays")
    if not isinstance(shape, list) or not shape or any(
        type(x) is not int or x <= 0 for x in shape
    ):
        raise ValueError("shape must contain positive integers")
    if type(item) is not int or item <= 0:
        raise ValueError("item_bytes must be a positive integer")
    penalty = _cost(data.get("request_penalty_bytes", 0), "request_penalty_bytes")
    parsed = []
    logical = 0
    for q in queries:
        if not isinstance(q, dict):
            raise ValueError("each query must be an object")
        start, stop = q["start"], q["stop"]
        weight = _cost(q.get("weight", 1), "weight")
        if not all(isinstance(v, list) and len(v) == len(shape) for v in (start, stop)):
            raise ValueError("query dimensionality mismatch")
        if any(
            type(a) is not int or type(b) is not int or not 0 <= a <= b <= n
            for a, b, n in zip(start, stop, shape)
        ):
            raise ValueError("invalid slice bounds")
        if not weight or any(a == b for a, b in zip(start, stop)):
            continue
        logical += math.prod(b - a for a, b in zip(start, stop)) * item * weight
        parsed.append((start, stop, weight))
    reports = []
    for chunks in candidates:
        if not isinstance(chunks, list) or len(chunks) != len(shape) or any(
            type(c) is not int or c <= 0 for c in chunks
        ):
            raise ValueError("invalid chunk shape")
        requests = fetched = 0
        for start, stop, weight in parsed:
            counts = []
            extents = []
            for a, b, c, n in zip(start, stop, chunks, shape):
                first, last = a // c, (b - 1) // c
                counts.append(last - first + 1)
                extents.append(min(n, (last + 1) * c) - first * c)
            requests += math.prod(counts) * weight
            fetched += math.prod(extents) * item * weight
        reports.append(
            {
                "chunks": chunks,
                "weighted_requests": requests,
                "weighted_fetched_bytes": fetched,
                "weighted_logical_bytes": logical,
                "read_amplification": fetched / logical if logical else None,
                "score": fetched + penalty * requests,
                "total_array_chunks": math.prod(
                    (n + c - 1) // c for n, c in zip(shape, chunks)
                ),
            }
        )
    reports.sort(key=lambda r: (r["score"], r["chunks"]))
    report = {
        "best": reports[0]["chunks"] if reports else None,
        "candidates": reports,
        "model": "uncompressed, no cache, unit-stride rectangular reads",
    }
    if frontier:
        report["pareto_chunks"] = _frontier(reports)
    return report


def main():
    """Read one UTF-8 JSON document and emit one machine-readable report."""
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON input path, or - for stdin")
    parser.add_argument(
        "--frontier", action="store_true",
        help="include nondominated chunk shapes by requests and fetched bytes",
    )
    args = parser.parse_args()
    try:
        raw = (
            sys.stdin.read()
            if args.input == "-"
            else Path(args.input).read_text(encoding="utf-8")
        )
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("input must be a JSON object")
        result = analyze(data, frontier=args.frontier)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
