"""Polymarket data: pick a universe of live markets and pull price histories.

Public, unauthenticated endpoints only:
  Gamma API      GET https://gamma-api.polymarket.com/events
  Data API v2    GET https://data-api.polymarket.com/v2/prices-history
The history endpoint caps start..end at 15 days, so long windows are pulled in
chunks. Results are cached in a small SQLite file so re-runs are cheap.
"""
from __future__ import annotations

import calendar
import json
import os
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
MAX_SPAN = 15 * 86400
UA = {"User-Agent": "polyfactors (+https://github.com/idk-life-man/polyfactors)"}
BUCKETS = {"1h": 3600, "6h": 21600, "12h": 43200, "1d": 86400}


def _get(url: str, params: dict):
    q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    req = urllib.request.Request(f"{url}?{q}", headers=UA)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(1.5 * 2 ** attempt)
                continue
            raise


@dataclass
class Market:
    token_id: str  # YES token; its price is the market's probability
    condition_id: str
    question: str
    event: str
    event_slug: str
    tags: list[str]
    volume: float
    price: float


def _json_list(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return []
    return x or []


def fetch_universe(events: int = 600, per_event: int = 3, min_days_left: float = 14,
                   pmin: float = 0.04, pmax: float = 0.96, get=_get, now: float | None = None) -> list[Market]:
    """Most-traded live markets: top `events` events by 24h volume, at most
    `per_event` markets from each (so one 100-candidate election can't swamp
    everything), skipping near-certain and soon-to-expire markets."""
    now = time.time() if now is None else now
    out = []
    for offset in range(0, events, 100):
        page = get(f"{GAMMA}/events", {"active": "true", "closed": "false", "order": "volume24hr",
                                         "ascending": "false", "limit": min(100, events - offset), "offset": offset})
        for e in page:
            cands = []
            for m in e.get("markets") or []:
                if m.get("closed") or not m.get("active", True):
                    continue
                toks, prices = _json_list(m.get("clobTokenIds")), _json_list(m.get("outcomePrices"))
                if not toks or not prices:
                    continue
                p = float(prices[0])
                end = m.get("endDate") or m.get("endDateIso")
                try:
                    left = (calendar.timegm(time.strptime(end[:19], "%Y-%m-%dT%H:%M:%S")) - now) / 86400
                except (TypeError, ValueError):
                    continue
                if not pmin < p < pmax or left < min_days_left:
                    continue
                cands.append(Market(str(toks[0]), m.get("conditionId", ""), m.get("question", ""),
                                    e.get("title", ""), e.get("slug", ""),
                                    [t.get("label", "") for t in (e.get("tags") or [])][:5],
                                    float(m.get("volumeNum") or m.get("volume") or 0), p))
            cands.sort(key=lambda m: -m.volume)
            out.extend(cands[:per_event])
        if len(page) < 100:
            break
    out.sort(key=lambda m: -m.volume)
    return out


class Cache:
    def __init__(self, path: str | None = None):
        path = path or os.path.join(os.path.expanduser("~"), ".cache", "polyfactors", "prices.sqlite")
        if path != ":memory:":
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("create table if not exists px (token text, bucket int, ts int, price real, primary key (token, bucket, ts))")
        self.db.execute("create table if not exists done (token text, bucket int, start int, end int, primary key (token, bucket, start, end))")

    def have(self, token, bucket, start, end):
        with self.lock:
            return self.db.execute("select 1 from done where token=? and bucket=? and start=? and end=?",
                               (token, bucket, start, end)).fetchone() is not None

    def put(self, token, bucket, start, end, rows):
        with self.lock:
            self.db.executemany("insert or replace into px values (?,?,?,?)", [(token, bucket, t, p) for t, p in rows])
            self.db.execute("insert or replace into done values (?,?,?,?)", (token, bucket, start, end))
            self.db.commit()

    def series(self, token, bucket, start, end):
        with self.lock:
            return dict(self.db.execute("select ts, price from px where token=? and bucket=? and ts>=? and ts<?",
                                    (token, bucket, start, end)).fetchall())


def windows(start: int, end: int, span: int = MAX_SPAN):
    s = start
    while s < end:
        yield s, min(s + span, end)
        s += span


def fetch_history(token: str, start: int, end: int, bucket: int, get=_get, cache: Cache | None = None) -> dict[int, float]:
    """{bucket start timestamp: price} for one token, pulled in <=15 day chunks.
    Only fully elapsed windows are cached."""
    out = {}
    for s, e in windows(start, end):
        if cache and cache.have(token, bucket, s, e):
            out.update(cache.series(token, bucket, s, e))
            continue
        rows, cursor = [], None
        for _ in range(20):
            page = get(f"{DATA}/prices-history", {"token_id": token, "start": s, "end": e,
                                                  "bucket_seconds": bucket, "limit": 1000, "cursor": cursor})
            rows += [(int(p["timestamp"]), float(p["price"])) for p in page.get("data", [])]
            pag = page.get("pagination") or {}
            cursor = pag.get("next_cursor")
            if not pag.get("has_more") or not cursor:
                break
        if cache and e <= time.time() - bucket:
            cache.put(token, bucket, s, e, rows)
        out.update(rows)
    return out


def fetch_all(markets: list[Market], days: float, bucket: int, get=_get, cache: Cache | None = None,
              workers: int = 8, end: int | None = None, progress=None):
    end = int((time.time() if end is None else end) // bucket * bucket)
    start = int(end - days * 86400) // bucket * bucket
    done = [0]

    def one(m):
        h = fetch_history(m.token_id, start, end, bucket, get=get, cache=cache)
        done[0] += 1
        if progress:
            progress(done[0], len(markets))
        return h

    if workers <= 1:
        series = [one(m) for m in markets]
    else:
        with ThreadPoolExecutor(workers) as ex:
            series = list(ex.map(one, markets))
    return series, start, end


def markets_to_json(ms: list[Market]) -> list[dict]:
    return [asdict(m) for m in ms]
