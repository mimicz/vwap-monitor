#!/usr/bin/env python3
"""除權息參考價快取：不論當初抓的日期區間，都能直接讀回。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import overnight_study as ov


class TestExCache(unittest.TestCase):
    def test_load_cache_regardless_of_range(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ex.json"
            p.write_text(json.dumps({"range": "20230523_20261218", "data": {"2409|2023-08-10": 19.6}}), encoding="utf-8")
            self.assertEqual(ov.load_ex_cache(p), {("2409", "2023-08-10"): 19.6})

    def test_missing_cache_returns_none(self):
        self.assertIsNone(ov.load_ex_cache(Path(tempfile.gettempdir()) / "no_such_ex_cache.json"))


if __name__ == "__main__":
    unittest.main()
