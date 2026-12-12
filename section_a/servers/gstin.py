"""GSTIN format + checksum validation (pure functions, no I/O).

GSTIN layout (15 chars): 2-digit state code, 10-char PAN (AAAAA9999A),
entity number (1-9 or A-Z), the letter 'Z', and a mod-36 check character.
"""
from __future__ import annotations

import re

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
# State / UT codes used in GSTINs (01-38, plus 97 "other territory").
VALID_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97"}


def normalize_gstin(raw: str | None) -> str:
    """Uppercase and drop spaces, dashes, dots and slashes that scans add."""
    if not raw:
        return ""
    return re.sub(r"[\s\-./:]", "", str(raw)).upper()


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        code = CHARSET.index(ch)
        prod = code * (2 if i % 2 else 1)
        total += prod // 36 + prod % 36
    return CHARSET[(36 - total % 36) % 36]


def validate_gstin(raw: str | None) -> dict:
    g = normalize_gstin(raw)
    problems: list[str] = []
    if len(g) != 15:
        problems.append(f"length is {len(g)}, expected 15")
    elif not GSTIN_RE.match(g):
        problems.append("does not match the GSTIN pattern 99AAAAA9999A9Z9")
    else:
        if g[:2] not in VALID_STATE_CODES:
            problems.append(f"unknown state code {g[:2]}")
        if gstin_check_char(g[:14]) != g[14]:
            problems.append("checksum character is wrong")
    return {
        "gstin": g,
        "valid": not problems,
        "state_code": g[:2] if len(g) >= 2 and g[:2].isdigit() else None,
        "problems": problems,
    }
