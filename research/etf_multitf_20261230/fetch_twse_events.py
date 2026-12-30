#!/usr/bin/env python3
"""從證交所公開網站下載研究標的的除權息、ETF 分割參考價與「是否含國外成分股」，存成 twse_events.json。

只讀公開資料，不登入富邦，盤中執行也不影響監控。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_1M = HERE.parents[1] / "data" / "1m"
URL_EX = "https://www.twse.com.tw/exchangeReport/TWT49U"
URL_SPLIT = "https://www.twse.com.tw/rwd/zh/split/TWTCAU"
URL_FUND = "https://openapi.twse.com.tw/v1/opendata/t187ap47_L"


def _iso(roc: str) -> str:
    y, mo, d = (int(x) for x in re.findall(r"\d+", roc)[:3])
    return f"{y + 1911:04d}-{mo:02d}-{d:02d}"


def _num(s: str) -> float:
    return float(str(s).replace(",", ""))


def parse_events(ex_payload: dict, split_payload: dict, fund_rows: list, symbols: set) -> dict:
    """ref：{代號: {日期: [事件前收盤, 官方參考價]}}；split：{代號: {日期: 1 拆幾}}；overseas：含國外成分股的代號。"""
    ref: dict = {}
    split: dict = {}
    for row in ex_payload.get("data") or []:
        if row[1].strip() in symbols:
            ref.setdefault(row[1].strip(), {})[_iso(row[0])] = [_num(row[3]), _num(row[4])]
    for row in split_payload.get("data") or []:
        sym = row[1].strip()
        if sym in symbols:
            prev, new = _num(row[4]), _num(row[5])
            ref.setdefault(sym, {})[_iso(row[0])] = [prev, new]
            split.setdefault(sym, {})[_iso(row[0])] = round(prev / new, 4)
    overseas = sorted(r["基金代號"].strip() for r in fund_rows
                      if r["基金代號"].strip() in symbols and r["是否包含國外成分股"] == "是")
    return {"ref": ref, "split": split, "overseas": overseas}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-12-29")
    args = ap.parse_args()

    import truststore
    truststore.inject_into_ssl()
    import requests

    def get(url: str, params: dict):
        r = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        payload = r.json()
        if isinstance(payload, dict) and payload.get("stat") != "OK":
            raise RuntimeError(f"{url} 查詢失敗：{payload.get('stat')}")
        return payload

    symbols = {p.stem.upper() for p in DATA_1M.glob("*.csv")}
    rng = {"startDate": args.start.replace("-", ""), "endDate": args.end.replace("-", ""), "response": "json"}
    ev = parse_events(get(URL_EX, rng), get(URL_SPLIT, rng), get(URL_FUND, {}), symbols)
    ev = {"source": [URL_EX, URL_SPLIT, URL_FUND], "range": [args.start, args.end], **ev}
    (HERE / "twse_events.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"除權息／分割 {sum(len(v) for v in ev['ref'].values())} 筆，分割 {ev['split']}，含國外成分 {ev['overseas']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
