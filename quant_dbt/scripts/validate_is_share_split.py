#!/usr/bin/env python3
"""
Check the SQL `is_share_split` macro against the Python it was translated from.

The Python uses Fraction(ratio).limit_denominator(10000) and asks whether the
smaller side is at most 20. SQL has no Fraction, so the macro tests the same
property a different way: whether ratio * k or k / ratio lands on an integer
for some k in 1..20. The two are equivalent in principle — this checks they
are equivalent in practice, including at the tolerance, which is where a
translation like this actually goes wrong.

6.665 * 3 = 19.995 is 0.005 from an integer. A looser epsilon reads Corteva's
spin-off as a 3-for-20 split and puts the bug straight back.

    python scripts/validate_is_share_split.py
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent.parent
TRADING = Path(os.environ.get('QUANT_TRADING_PATH', HERE.parent)).expanduser()

# Real splits, real spin-offs, and the awkward cases between them.
RATIOS = [
    # Ordinary forward splits.
    2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, 25.0,
    1.5,            # 3-for-2
    1.05,           # 21-for-20 stock dividend
    1.25,           # 5-for-4
    # Reverse splits.
    0.5, 0.125, 1 / 3, 0.05, 1 / 7, 0.2,
    # Spin-offs the provider recorded as splits.
    6.665,          # Corteva, seed business
    1.253,          # GE Vernova
    1.0837, 2.4391, 3.1416, 1.7321,
    0.9535,         # Honeywell: reverse split and spin-off together
    # Near-misses: close to a small fraction but not one.
    6.6651, 1.4999, 2.0001, 19.995 / 3,
    # Degenerate.
    1.0,
]


def main() -> int:
    sys.path.insert(0, str(TRADING))
    from quant import fundamentals as F          # noqa: PLC0415

    macro = (HERE / 'macros' / 'is_share_split.sql').read_text()
    body = macro.split('{% macro is_share_split(ratio) %}')[1]
    body = body.split('{% endmacro %}')[0]
    expression = body.replace('{{ ratio }}', 'r').strip()

    con = duckdb.connect()
    # Cast explicitly: a bare decimal literal arrives as DECIMAL, and the
    # macro's rounding behaves differently on a fixed-point type than on the
    # DOUBLE a real split table holds.
    rows = ', '.join(f'(cast({r!r} as double))' for r in RATIOS)
    sql_results = con.sql(
        f'select r, {expression} as is_split from (values {rows}) as t(r)'
    ).fetchall()

    mismatches = []
    for ratio, sql_says in sql_results:
        ratio = float(ratio)
        py_says = F.is_share_split(ratio)
        if bool(sql_says) != bool(py_says):
            f = Fraction(float(ratio)).limit_denominator(10_000)
            mismatches.append(
                f'{ratio:>12.6g}  sql={bool(sql_says)!s:<5} '
                f'python={py_says!s:<5} (as a fraction {f.numerator}/{f.denominator})')

    if mismatches:
        print(f'{len(mismatches)} of {len(RATIOS)} ratios disagree:\n')
        for line in mismatches:
            print(f'  {line}')
        return 1

    splits = sum(1 for _r, s in sql_results if s)
    print(f'{len(RATIOS)} ratios agree with Python '
          f'({splits} read as splits, {len(RATIOS) - splits} as spin-offs)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
