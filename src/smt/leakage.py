"""Deduplication and leakage checks between training, development and test records.

Exact duplicates are found by the normalised-text hash. Near duplicates use MinHash over 3-word shingles: the share of
equal signature positions estimates Jaccard similarity. Both are reported, and the asserts at the end are the ones the
design makes a rule (no shared layouts, no shared documents between train and dev/test).
"""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
from numpy.typing import NDArray

from smt.data import Record, normalised_text

NPERM = 64
_P = (1 << 61) - 1


def shingles(text: str, n: int = 3) -> set[int]:
    words = normalised_text(text).split()
    grams = {" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") % _P for g in grams}


def _perms(seed: int = 1) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    rng = np.random.default_rng(seed)
    return rng.integers(1, _P, NPERM, dtype=np.uint64), rng.integers(0, _P, NPERM, dtype=np.uint64)


def signature(text: str) -> NDArray[np.uint64]:
    a, b = _perms()
    s = np.fromiter(shingles(text), dtype=np.uint64)
    out = np.empty(NPERM, dtype=np.uint64)
    for i in range(NPERM):
        ai, bi = int(a[i]), int(b[i])
        out[i] = min((ai * int(x) + bi) % _P for x in s)
    return out


def near_duplicates(
    a: NDArray[np.uint64], b: NDArray[np.uint64], threshold: float = 0.8, same: bool = False
) -> list[tuple[int, int, float]]:
    """Pairs (i, j) whose estimated Jaccard similarity is at least `threshold`. `same` skips i >= j."""
    found: list[tuple[int, int, float]] = []
    for i in range(len(a)):
        sim = (b == a[i]).mean(axis=1)
        for j in np.flatnonzero(sim >= threshold):
            if not same or j > i:
                found.append((i, int(j), float(sim[j])))
    return found


def leakage_report(
    train: list[Record], dev: list[Record], test: list[Record], threshold: float = 0.8
) -> dict[str, object]:
    def hashes(rs: list[Record]) -> Counter[str]:
        return Counter(r.text_hash for r in rs)

    ht, hd, hs = hashes(train), hashes(dev), hashes(test)
    sig = {k: np.array([signature(r.prompt) for r in v]) for k, v in (("train", train), ("dev", dev), ("test", test))}
    near_dev = near_duplicates(sig["train"], sig["dev"], threshold) if len(dev) else []
    near_test = near_duplicates(sig["train"], sig["test"], threshold) if len(test) else []
    near_train = near_duplicates(sig["train"], sig["train"], threshold, same=True)
    layouts = {k: sorted({r.layout for r in v}) for k, v in (("train", train), ("dev", dev), ("test", test))}
    return {
        "n": {"train": len(train), "dev": len(dev), "test": len(test)},
        "layouts": layouts,
        "exact_duplicates_within_train": sum(c - 1 for c in ht.values() if c > 1),
        "exact_shared_train_dev": len(set(ht) & set(hd)),
        "exact_shared_train_test": len(set(ht) & set(hs)),
        "near_duplicate_pairs_within_train": len(near_train),
        "near_duplicate_pairs_train_dev": len(near_dev),
        "near_duplicate_pairs_train_test": len(near_test),
        "near_duplicate_threshold": threshold,
    }


def assert_no_leakage(report: dict[str, object]) -> None:
    layouts: dict[str, list[str]] = report["layouts"]  # type: ignore[assignment]
    if set(layouts["train"]) & (set(layouts["dev"]) | set(layouts["test"])):
        raise AssertionError(f"a training layout is also used in dev or test: {layouts}")
    if set(layouts["dev"]) & set(layouts["test"]):
        raise AssertionError("dev and test share a layout")
    for key in ("exact_shared_train_dev", "exact_shared_train_test"):
        if report[key]:
            raise AssertionError(f"{key} = {report[key]}")
