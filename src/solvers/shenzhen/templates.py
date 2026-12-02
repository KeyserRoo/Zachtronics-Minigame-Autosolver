"""Canonical 20x22 corner glyph templates for Shenzhen Solitaire card recognition."""

from __future__ import annotations

import base64
import zlib

import numpy as np
from numpy.typing import NDArray

PATCH_OFFSET_X = 6
PATCH_OFFSET_Y = 6
PATCH_WIDTH = 22
PATCH_HEIGHT = 20

_COMPRESSED_TEMPLATES: dict[str, str] = {
    "1": (
        "eNpjZsYHWDAYQBYLEgfIY2QEsRiZZbL32jGCAZgPBnEHv3z54sCIApgZjwIFv9jDuFCljDtf"
        "I4kCAQMDEDEwcINEGZAAdlEGmKgdhigPVlEuoKgtDUQ5sYpyAEVtiBQlCgAAvL4zAA=="
    ),
    "2": (
        "eNpjZGZmZmQEYhAJpkGAESzKyAhhgsUYoQAsAOeA9YGA1Ixzb0618zEyMjAwQESAlNmzzyBw"
        "X4oBJgqkWM99hoANUIUgLQzunz+/jzLq+fz5EzcDApR//ryAgYHp/efPxgzowBZohBS6INvh"
        "z58vM6KLAo39HI4uGAQUXIQuqPLm8+dr3GiCHBc+f36ng650IVB/BLpgOshjH4GgHEnQ+APU"
        "x58rEIICd2GCn8sZSAcAnwhV0g=="
    ),
    "3": (
        "eNpjZGZmZmQEYhAJpkGAESzKyAhhgsUYoQAsAOeA9YGA+KRL726tNGFkZGBggIgAKc1Xn8Eg"
        "nAEmCqSYzwNFPgDxWz6oKSBZDaBANpvDx8+fHRgQQLu2tpqFgfHJ58+RDOjAC6hDAU1sDsi2"
        "WgZsoss50UTD+9YBbZuCYS5D7ufP75C4Lrm5/kDK6fPnT2yoivx5JPd+/nwOSa3ax89QUIxs"
        "YhxUcBWqRXrzrr57tN2fgRwAAH4yVlQ="
    ),
    "4": (
        "eNpjZGJiYmQEYhAJpkGAESzKyMjMBBVjBnPBQozMzIxwDpDHwABiMQAh09rPn+cyQPlwkPD5"
        "8+c5CC4DWErxDUwUSSnTvs9oakGg6PPnexiiWu8/z1yCLsp65vN9PgzR1s+f3RjQRS0/fZ7J"
        "wLAYVZTr5mc42A4Xnf4Zi6jHZ2yiLBwQsPLz5wUcbGj+ANk2mwEDLMIqShAAAMh5WzA="
    ),
    "5": (
        "eNpjZGZmZmQEYhAJpkGAESzKyAhhgsUYoQAsAOeA9YFB32cwmMvAwAARAFNX0ETBlDxQ5A0Q"
        "TINqZQCD1M+fdzFggFWfP9czoguyvAaa8PH5NEkUUcUPEMteyaAIG+2c07obKLwB0/D6z58/"
        "sGKIKgAVayC4zLXbmYCULVBUES7Ic+rz5y3Wou63Pn9+iKR1xmcYCEISZVsKEftQimpR8M7n"
        "b07NUGQgBwAAZtJYig=="
    ),
    "6": (
        "eNpjZGJiYmQEYhAJpkGAESzKyMjMBBVjBnPBQozMzIxwDpDHwABiMTAyMK36/Pm9IQOUDwOp"
        "nz9/zmZAAiApzXefP6+BqEEo5Tj3+fNdQQY0MAGoP40RTdD7Mwjc8kQRFHr+GQJSkUUnAQWu"
        "7Xn/+fMbGSQ3vPn8uZuBQe3V58+FCFF1oFIhID3j8+cFCFFRoKg+kN78+XMHkrl3Pn8+b6PQ"
        "AJQMRBINgzrh8xEUJ7dBBK/IoXrDfOXNV/vLWRjIAAAXG1iE"
    ),
    "7": (
        "eNpjZsYHWDAYQBYLEgfIY2RkZj76BQ7eiDKCZBiBAEm0ihEOEKKPeRhBmsGiXDwgoPnhy5c0"
        "qDoGBiACg4VfvlxlZYABqKgp0IBABjTAeOTLlyOM6KLhQKU26IIc97582YAuyFD55ctnLXRB"
        "8bdfvszGUDr7y5f3UuiC+p+/fGnHULrvy5dXfOiCgUBXFTKQCwArwkuV"
    ),
    "8": (
        "eNpjZMQHmDEYQBYzEgfIY2AAsRj0Vt1/scuTAQTAfDCI+vQZBLoZkACj0jug0Acg9oEohgin"
        "f/78WFH44OfPs5EVN3z+vB5MbkIWdfr8+VNX+cvPn4uQRRkOgy37/IoTRS3ECZ8/z0QWvfH5"
        "81Z5wQlAYSmEoBiQqwSkX3z+HIoQVQGKajIwML/6/DkQyYTnnz8f1JKdD5SURBIth1r2eRaK"
        "y+ZBBPexo4gyOG988GJnPAM5AADAWGU5"
    ),
    "9": (
        "eNpjZGZmZmQEYhAJpkGAESzKyAhhgsUYoQAsAOeA9YGB2Yobrw5UcjAyMDBABEBU46fPIHBN"
        "GSYKooI/Q8ExNqhKELj1+fNlF40OoHAoAxyIArnGQHrb589dCFFtoKgIkJ7x+fN8hCjrh8+f"
        "WxkZFF98/pyFEGWYA1R8fsvbz5/fSiGJCt2GuqGCARkIrQI7+DATAyoQBip/JY8myFCO6lgI"
        "sAKaMBNdUOD+589XONBFN3z+/F6XgTwAAI/VWPo="
    ),
    "DG": (
        "eNqFkO9tgzAQxY+vRUF0AiaIzARROwFyJ4iYINZNUJQNPEIZITcCHgGPcCu8jzVuSECK1JPs"
        "5/v53fkPFUVBlMYyZ12CMiX6W2ZG98jgkeS6f+KdX9EvxH0ecOWrhLoJ7ROqItQx1sQ7+4CW"
        "jPYMqVfU+Cr6pBax3ThF8bloj+0tqnlka9jNM8bqQT8UAGNEOEPd2ld7giecYMml/ckmeJjY"
        "WTQNDDx3nQwudTnczgSVzgn55LvXm5I6TTKV5Nz2wQIInZYj5QmPaoa5TEbBcfc9t296+wEu"
        "a/4L5DBgqA=="
    ),
    "DR": (
        "eNqVj+ENwiAQhY/0p9EF6gTGCUhcoC6g8b9GFygjsICdoGEFJmCCG+Et0nKcrSb88SU83n1w"
        "RzBN0xgzr+yyZxmhxpQozKgELIX0/YiINBSP/KIMtaRiNyTSG9JSdMJAFVXpHsENEfz8AA6B"
        "kRDd9RwAr9TBH+cJbo4ecad0K0AscLvMTF5pK0eqMBzsBSky8FjpGxxHjJ21drPSrs8T+uov"
        "/qH3Kv16fgK1uTqa"
    ),
    "DW": (
        "eNpjZsYHWDAYQBYLEgfIY2QEsRiBkJkRAsB8EFh+ct+Zs0BwZt/J5YwwwPxp5v9vl69du/zt"
        "/8xPjHBdl2dtFQXRoltnXQYLMDAA0Y9LAgxgIHDpB4QBEv2ZDGUzpP5kgIMfmTBW5g8k0SwY"
        "K+sHQbX0FU2HsdKxiqYhif5MgrGSID4GABEGPb4="
    ),
    "F": (
        "eNpjYGRkZGAAYhAJpkGAASzKwABhgsUYoAAsAOeA9REAclMn8WEIms9fPHlXCJogxyKNZLbA"
        "DelIQj7GDDJ1ke1pDA7LEYKdy/tnZdVy7VmXE7cOITqJgSFo5iaGLY838a4MgotOk/BuZZic"
        "yjWpSi6zHy66hDlpSef8LdWBDAIrzeCiG2bY7ri10ebgkRmLDunARfvTWtZW3TkyKWlCmdYC"
        "uOiy/ku7T++TXvVwhjLDLLioVIyB/6LknjsnirNYliCcFif4ZHdqnHGEPEMFQq1zq/PXlYdC"
        "XeXE+9dKw0VX9ud9e1sbYWV5BEk/Q/v+a9+OFm7vWOcPFQAAVUVSjg=="
    ),
}


def load_glyph_templates() -> dict[str, NDArray[np.float32]]:
    """Decode the 13 canonical corner glyph templates as (20, 22) float32 arrays in [0, 1]."""
    result: dict[str, NDArray[np.float32]] = {}
    for glyph, payload in _COMPRESSED_TEMPLATES.items():
        raw = zlib.decompress(base64.b64decode(payload))
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((PATCH_HEIGHT, PATCH_WIDTH))
        result[glyph] = arr.astype(np.float32) / 255.0
    return result
