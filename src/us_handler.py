"""Alpha158 for the US data: identical to qlib's handler except for one field.

Yahoo OHLCV (the Phase-C source of data/us/qlib_bin) has no intraday VWAP and no
turnover/amount, so qlib's `$vwap` has no raw field behind it. Alpha158's price group
contributes exactly one such column ("$vwap/$close", feature VWAP0); everything else
uses $open/$high/$low/$close/$volume/$factor, which all exist.

So this subclass keeps Alpha158 byte-for-byte -- same 158 expressions, same names, same
default processors (infer_processors=[]) -- and replaces that ONE expression with the
standard typical-price estimate (high+low+close)/3. Nothing else is touched, and the
substitution is asserted, not assumed.
"""
from __future__ import annotations

from qlib.contrib.data.handler import Alpha158

VWAP_PROXY = "($high+$low+$close)/3"


def feature_config():
    """Alpha158's own 158 (expression, name) pairs, with the single $vwap column proxied.

    Alpha158.get_feature_config() does not touch self (it only builds the Alpha158DL config),
    so calling it unbound guarantees the list stays byte-identical to qlib's.
    """
    fields, names = Alpha158.get_feature_config(None)
    n = 0
    for i, expr in enumerate(fields):
        if "$vwap" in expr:
            fields[i] = expr.replace("$vwap", VWAP_PROXY)
            n += 1
    assert n == 1, "expected exactly one $vwap expression in Alpha158, found %d" % n
    assert len(fields) == len(names) == 158, "Alpha158 must stay at 158 features"
    return fields, names


class UsAlpha158(Alpha158):
    """Alpha158 with the single $vwap column proxied by the typical price."""

    def get_feature_config(self):
        return feature_config()
