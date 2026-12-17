"""Tests for sip_bot.py with a fake broker and fake quotes (no network, no orders)."""
import sys
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sip_bot  # noqa: E402

NY = ZoneInfo("America/New_York")
DAY = "2026-11-17"
T = datetime(2026, 11, 17, 9, 36, tzinfo=NY)
PRE = sip_bot.prefix(DAY)


class FakeBroker:
    def __init__(self, equity=100_000.0, shortable=True):
        self.equity = equity
        self.orders = []
        self.past = []      # filled orders from earlier days
        self.pos = {}
        self.shortable = shortable

    def account(self):
        return {"equity": self.equity, "cash": self.equity}

    def positions(self):
        return dict(self.pos)

    def orders_today(self, since):
        return [dict(o) for o in self.orders]

    def order_history(self, since):
        return [dict(o) for o in self.past + self.orders if o["filled_qty"] > 0]

    def asset(self, symbol):
        return {"tradable": True, "shortable": self.shortable, "easy_to_borrow": self.shortable}

    def stop_order(self, symbol, qty, side, stop_price, cid):
        self.orders.append({"id": cid, "cid": cid, "symbol": symbol, "side": side, "type": "stop", "status": "new",
                            "qty": qty, "filled_qty": 0.0, "filled_avg_price": None, "stop_price": round(stop_price, 2)})

    def market_order(self, symbol, qty, side, cid):
        o = {"id": cid, "cid": cid, "symbol": symbol, "side": side, "type": "market", "status": "new",
             "qty": qty, "filled_qty": 0.0, "filled_avg_price": None, "stop_price": None}
        self.orders.append(o)
        if "-x-" in cid:  # end-of-day close-outs fill at once
            o.update(status="filled", filled_qty=qty)
            self.pos.pop(symbol, None)

    def move_stop(self, oid, stop_price, cid):
        old = next(o for o in self.orders if o["id"] == oid)
        old["status"] = "replaced"
        self.orders.append(dict(old, id=cid, cid=cid, status="new", stop_price=round(stop_price, 2)))

    def cancel(self, oid):
        for o in self.orders:
            if o["id"] == oid:
                o["status"] = "canceled"

    def fill(self, cid, price):
        o = next(o for o in self.orders if o["cid"].startswith(cid))
        o.update(status="filled", filled_qty=o["qty"], filled_avg_price=price)
        q = o["qty"] if o["side"] == "buy" else -o["qty"]
        self.pos[o["symbol"]] = {"qty": float(q), "market_value": q * price, "avg_entry_price": price}


def picks():
    out = []
    for i, (s, side, lvl, dist) in enumerate([("AAA", "long", 100, 0.5), ("BBB", "short", 50, 0.3),
                                              ("CCC", "long", 200, 1.0), ("DDD", "long", 80, 0.4),
                                              ("EEE", "short", 40, 0.2), ("FFF", "long", 25, 0.1),
                                              ("GGG", "long", 60, 0.3)], start=1):
        out.append({"symbol": s, "side": side, "level": lvl, "stop_dist": dist, "rank": i, "rvol": 10 - i, "atr": dist * 10})
    return out


def quiet(ps):
    """Quotes where nothing has reached its level yet."""
    q = {}
    for p in ps:
        px = p["level"] * (0.99 if p["side"] == "long" else 1.01)
        q[p["symbol"]] = {"last": px, "high": px, "low": px}
    return q


def broke(q, p, last=None):
    px = last if last is not None else p["level"] * (1.0005 if p["side"] == "long" else 0.9995)
    q[p["symbol"]] = {"last": px, "high": max(px, p["level"]), "low": min(px, p["level"])}


PINNED = {"SIP_MAX_INVESTED_PCT": 50.0, "SIP_RISK_PCT": 0.5, "SIP_MAX_POS_PCT": 10.0, "SIP_BREAKEVEN_R": None}


class EntryBase(unittest.TestCase):
    def setUp(self):
        self.b = FakeBroker()
        self.p = picks()
        self.plan = {"events": []}
        # the entry tests use a 50% limit with positions of ~10% and no breakeven move, whatever config.py says
        self._saved = {k: getattr(sip_bot.config, k, None) for k in PINNED}
        for k, v in PINNED.items():
            setattr(sip_bot.config, k, v)

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(sip_bot.config, k, v)

    def run_once(self, quotes, entries=True):
        sip_bot.manage(self.b, self.p, DAY, T, T, entries, self.plan, quotes=quotes)

    def entries(self):
        return [o for o in self.b.orders if "-e-" in o["cid"]]


class EntryTests(EntryBase):
    def test_nothing_until_a_breakout(self):
        self.run_once(quiet(self.p))
        self.assertEqual(self.b.orders, [])

    def test_first_breakout_gets_the_room_not_the_top_rank(self):
        q = quiet(self.p)
        broke(q, self.p[2])   # CCC (rank 3) breaks out first
        broke(q, self.p[4])   # EEE (rank 5, short)
        self.run_once(q)
        got = {o["symbol"]: o for o in self.entries()}
        self.assertEqual(set(got), {"CCC", "EEE"})
        self.assertEqual(got["CCC"]["cid"], PRE + "e-CCC-a20000")   # aimed-for price in cents
        self.assertEqual((got["CCC"]["type"], got["CCC"]["side"]), ("market", "buy"))
        self.assertEqual(got["EEE"]["side"], "sell")
        # a breakout is acted on once
        self.run_once(q)
        self.assertEqual(len(self.entries()), 2)

    def test_limit_counts_unfilled_market_orders_and_skips_when_full(self):
        q = quiet(self.p)
        for p in self.p[:6]:
            broke(q, p)   # six break out in the same few seconds; each position is ~10% of the account
        self.run_once(q)
        self.assertEqual([o["symbol"] for o in self.entries()], ["AAA", "BBB", "CCC", "DDD", "EEE"])
        fff = next(p for p in self.p if p["symbol"] == "FFF")
        self.assertEqual(fff["state"], "missed: no room")
        # FFF is not retried later even if room frees up (same as the backtest)
        self.b.fill(PRE + "e-AAA", 100.05)
        self.b.pos.pop("AAA")   # stopped out
        self.run_once(q)
        self.assertNotIn("FFF", [o["symbol"] for o in self.entries()])

    def test_full_account_limit_allows_ten_positions(self):
        sip_bot.config.SIP_MAX_INVESTED_PCT = 100.0
        more = picks() + [dict(p, symbol=p["symbol"] + "X", rank=p["rank"] + 7) for p in picks()]
        q = quiet(more)
        for p in more:
            broke(q, p)
        sip_bot.manage(self.b, more, DAY, T, T, True, self.plan, quotes=q)
        self.assertEqual(len(self.entries()), 10)   # ten positions of ~10% each, then the limit is full

    def test_room_frees_after_an_exit(self):
        q = quiet(self.p)
        for p in self.p[:5]:
            broke(q, p)
        self.run_once(q)
        for o in self.entries():
            self.b.fill(o["cid"], o["qty"] and next(p["level"] for p in self.p if p["symbol"] == o["symbol"]))
        self.b.pos.pop("AAA")   # AAA was stopped out: room for one more
        broke(q, self.p[6])     # GGG breaks out now
        self.run_once(q)
        self.assertIn("GGG", [o["symbol"] for o in self.entries()])

    def test_fill_places_stop_and_records_slippage(self):
        q = quiet(self.p)
        broke(q, self.p[0])
        broke(q, self.p[1])
        self.run_once(q)
        self.b.fill(PRE + "e-AAA", 100.10)   # aimed 100.00 -> 0.10% worse
        self.b.fill(PRE + "e-BBB", 49.95)    # short aimed 50.00 -> 0.10% worse
        self.run_once(q)
        self.run_once(q)
        stops = {o["symbol"]: o for o in self.b.orders if "-s-" in o["cid"]}
        self.assertEqual((stops["AAA"]["side"], stops["AAA"]["qty"], stops["AAA"]["stop_price"]), ("sell", 99, 99.6))   # sized at the price seen at the breakout (100.05)
        self.assertEqual((stops["BBB"]["side"], stops["BBB"]["stop_price"]), ("buy", 50.25))
        fills = {e["symbol"]: e for e in self.plan["events"] if e["event"] == "entry filled"}
        self.assertAlmostEqual(fills["AAA"]["slippage_pct"], 0.1, places=3)
        self.assertAlmostEqual(fills["BBB"]["slippage_pct"], 0.1, places=3)

    def test_not_shortable_is_skipped(self):
        self.b.shortable = False
        q = quiet(self.p)
        broke(q, self.p[1])
        self.run_once(q)
        self.assertEqual(self.entries(), [])
        self.assertTrue(any(e["event"].startswith("skipped: not shortable") for e in self.plan["events"]))

    def test_no_entries_after_cutoff(self):
        q = quiet(self.p)
        broke(q, self.p[0])
        self.run_once(q, entries=False)
        self.assertEqual(self.b.orders, [])

    def test_flatten_closes_only_own_positions(self):
        q = quiet(self.p)
        broke(q, self.p[0])
        broke(q, self.p[1])
        self.run_once(q)
        self.b.fill(PRE + "e-AAA", 100.10)
        self.b.fill(PRE + "e-BBB", 49.95)
        self.run_once(q)
        self.b.pos["XOM"] = {"qty": 10.0, "market_value": 1000.0, "avg_entry_price": 100}   # crossover bot
        sip_bot.flatten(self.b, DAY, T, self.plan, T)
        closes = {o["symbol"]: o for o in self.b.orders if "-x-" in o["cid"]}
        self.assertEqual(set(closes), {"AAA", "BBB"})
        self.assertEqual((closes["AAA"]["side"], closes["BBB"]["side"]), ("sell", "buy"))
        self.assertIn("XOM", self.b.pos)
        self.assertTrue(all(o["status"] != "new" for o in self.b.orders if o["type"] == "stop"))


class SlowBroker(FakeBroker):
    """Like Alpaca: a cancel takes a few checks to confirm, and shares stay reserved until it does."""

    def __init__(self, checks=3):
        super().__init__()
        self.checks, self.waiting, self.rejected, self.broken = checks, {}, [], set()

    def cancel(self, oid):
        o = next(o for o in self.orders if o["id"] == oid)
        o["status"] = "pending_cancel"
        self.waiting[oid] = self.checks

    def orders_today(self, since):
        for oid in list(self.waiting):
            self.waiting[oid] -= 1
            if self.waiting[oid] < 0:
                next(o for o in self.orders if o["id"] == oid)["status"] = "canceled"
                del self.waiting[oid]
        return super().orders_today(since)

    def market_order(self, symbol, qty, side, cid):
        reserved = any(o["symbol"] == symbol and o["status"] in sip_bot.WORKING_STATUSES for o in self.orders)
        if "-x-" in cid and (reserved or symbol in self.broken):
            self.rejected.append(symbol)
            raise RuntimeError("insufficient qty available for order")
        super().market_order(symbol, qty, side, cid)


def past(symbol, side, qty, cid="sip-20261110-e-"):
    return {"cid": cid + symbol, "symbol": symbol, "side": side, "filled_qty": float(qty)}


def held(qty):
    return {"qty": float(qty), "market_value": qty * 10.0, "avg_entry_price": 10.0}


class FlattenTests(unittest.TestCase):
    def setUp(self):
        self.b, self.plan = SlowBroker(), {"events": []}
        self._wait, sip_bot.FLATTEN_ROUND_SECONDS = sip_bot.FLATTEN_ROUND_SECONDS, 0

    def tearDown(self):
        sip_bot.FLATTEN_ROUND_SECONDS = self._wait

    def open_today(self, sym, side="buy", qty=73):
        cid = PRE + "e-" + sym
        self.b.market_order(sym, qty, side, cid)
        self.b.fill(cid, 10.0)
        self.b.stop_order(sym, qty, "sell" if side == "buy" else "buy", 9.0, PRE + "s-" + sym)

    def flatten(self, seconds=5):
        return sip_bot.flatten(self.b, DAY, T, self.plan, T, deadline=sip_bot.now_ny() + sip_bot.timedelta(seconds=seconds))

    def closes(self):
        return {o["symbol"]: (o["side"], o["qty"]) for o in self.b.orders if "-x-" in o["cid"]}

    def test_waits_for_the_cancel_to_be_confirmed(self):
        self.open_today("ITW")
        self.open_today("KEY", "sell", 1110)
        self.assertEqual(self.flatten(), {})
        self.assertEqual(self.b.rejected, [])
        self.assertEqual(self.closes(), {"ITW": ("sell", 73), "KEY": ("buy", 1110)})
        self.assertEqual(self.b.pos, {})

    def test_one_failure_does_not_stop_the_rest_and_is_reported(self):
        for s in ("AAA", "BBB", "CCC"):
            self.open_today(s)
        self.b.broken = {"AAA"}
        self.assertEqual(self.flatten(0.2), {"AAA": 73})
        self.assertEqual(set(self.b.pos), {"AAA"})
        self.assertGreater(len(self.b.rejected), 1)   # it kept trying

    def test_closes_leftovers_from_earlier_days(self):
        self.b.past = [past("DASH", "buy", 120), past("L", "sell", 189), past("L", "buy", 164, "sip-20261110-s-")]
        self.b.pos = {"DASH": held(120), "L": held(-25)}
        self.assertEqual(self.flatten(), {})
        self.assertEqual(self.closes(), {"DASH": ("sell", 120), "L": ("buy", 25)})

    def test_leaves_other_bots_positions_alone(self):
        # XOM was never ours. DASH was ours, was closed by hand, and the crossover bot bought it later.
        self.b.past = [past("XOM", "buy", 10, "abc-"), past("DASH", "buy", 120), past("DASH", "sell", 120, "by-hand-"),
                       past("DASH", "buy", 50, "abc-")]
        self.b.pos = {"XOM": held(10), "DASH": held(50)}
        self.assertEqual(self.flatten(), {})
        self.assertEqual(self.closes(), {})

    def test_retry_gets_a_new_order_id(self):
        self.open_today("AAA")
        self.b.orders.append({"id": "x1", "cid": PRE + "x-AAA", "symbol": "AAA", "side": "sell", "type": "market",
                              "status": "rejected", "qty": 73, "filled_qty": 0.0, "filled_avg_price": None, "stop_price": None})
        self.assertEqual(self.flatten(), {})
        self.assertIn(PRE + "x-AAA-2", [o["cid"] for o in self.b.orders])

    def test_survives_a_connection_error(self):
        self.open_today("AAA")
        real, fails = self.b.positions, [1, 1]

        def flaky():
            if fails:
                fails.pop()
                raise ConnectionError("down")
            return real()
        self.b.positions = flaky
        self.assertEqual(self.flatten(), {})
        self.assertEqual(self.b.pos, {})


class StopTests(unittest.TestCase):
    """Partial fills, refused stops and refused entries, as Alpaca really behaved."""

    def setUp(self):
        self.b, self.plan = SlowBroker(checks=0), {"events": []}
        self.b.stop_error = {}
        real = self.b.stop_order

        def stop_order(symbol, qty, side, price, cid):
            if symbol in self.b.stop_error:
                raise RuntimeError(self.b.stop_error[symbol])
            real(symbol, qty, side, price, cid)
        self.b.stop_order = stop_order
        self.p = [self.pick("AAA"), self.pick("BBB")]
        self.q = {s: {"last": 100.0, "high": 100.0, "low": 100.0} for s in ("AAA", "BBB")}
        self._be = sip_bot.config.SIP_BREAKEVEN_R
        sip_bot.config.SIP_BREAKEVEN_R = None

    def tearDown(self):
        sip_bot.config.SIP_BREAKEVEN_R = self._be

    def pick(self, s):
        return {"symbol": s, "side": "long", "level": 100.0, "stop_dist": 0.5, "rank": 1, "rvol": 5, "atr": 5, "state": "entered"}

    def entry(self, sym, qty, filled, sign=1):
        """Put an entry in the account with `filled` of `qty` shares done."""
        cid = PRE + "e-" + sym + "-a10000"
        self.b.orders = [o for o in self.b.orders if o["cid"] != cid]
        self.b.orders.append({"id": cid, "cid": cid, "symbol": sym, "side": "buy" if sign > 0 else "sell", "type": "market",
                              "status": "filled" if filled == qty else "partially_filled", "qty": qty,
                              "filled_qty": float(filled), "filled_avg_price": 100.0, "stop_price": None})
        self.b.pos[sym] = {"qty": float(filled) * sign, "market_value": filled * 100.0 * sign, "avg_entry_price": 100.0}

    def go(self, entries=False):
        sip_bot.manage(self.b, self.p, DAY, T, T, entries, self.plan, quotes=self.q)

    def stops(self, sym="AAA"):
        return [(o["qty"], o["stop_price"], o["type"], o["status"]) for o in self.b.orders if o["symbol"] == sym and "-s-" in o["cid"]]

    def test_later_fills_get_a_stop_too(self):
        self.entry("AAA", 189, 164)
        self.go()
        self.entry("AAA", 189, 189)
        self.go()
        self.go()
        self.assertEqual([(s[0], s[1]) for s in self.stops()], [(164, 99.5), (25, 99.5)])
        fills = [e for e in self.plan["events"] if e["event"] == "entry filled"]
        self.assertEqual([e["qty"] for e in fills], [189])   # one row, with the full size

    def test_added_shares_use_the_breakeven_price(self):
        sip_bot.config.SIP_BREAKEVEN_R = 1.0
        self.entry("AAA", 189, 164)
        self.go()
        self.q["AAA"] = {"last": 100.7, "high": 100.7, "low": 100.6}
        self.go()
        self.entry("AAA", 189, 189)
        self.go()
        self.assertEqual([s[1] for s in self.stops() if s[3] == "new"], [100.0, 100.0])

    def test_price_already_past_the_stop_closes_at_market(self):
        self.entry("AAA", 189, 189)
        self.b.stop_error["AAA"] = "stop price must be less than current price"
        self.go()
        self.assertEqual([(s[0], s[2]) for s in self.stops()], [(189, "market")])
        self.go()                                     # still working: not sold twice
        self.assertEqual(len(self.stops()), 1)
        o = next(o for o in self.b.orders if "-s-" in o["cid"])
        o.update(status="filled", filled_qty=o["qty"])
        self.go()                                     # filled, but the position list is a moment behind
        self.assertEqual(len(self.stops()), 1)

    def test_wash_trade_refusal_waits_unless_past_the_stop(self):
        self.entry("AAA", 189, 164)
        self.b.stop_error["AAA"] = "potential wash trade detected"
        self.go()
        self.assertEqual(self.stops(), [])            # price is fine: wait for the rest to fill
        self.q["AAA"]["last"] = 99.4
        self.go()                                     # past the stop: drop the rest of the entry...
        self.assertEqual(self.b.orders[0]["status"], "pending_cancel")
        self.go()
        self.go()                                     # ...then close what filled
        self.assertEqual([(s[0], s[2]) for s in self.stops()], [(164, "market")])

    def test_one_refused_stop_does_not_hold_up_the_others(self):
        self.entry("AAA", 189, 164)
        self.entry("BBB", 189, 189)
        self.b.stop_error["AAA"] = "potential wash trade detected"
        self.go()
        self.assertEqual([s[0] for s in self.stops("BBB")], [189])

    def test_no_new_stop_after_the_stop_filled(self):
        self.entry("AAA", 189, 189)
        self.go()
        self.b.orders[-1].update(status="filled", filled_qty=189)
        self.go()                                     # position list still shows the shares
        self.assertEqual(len(self.stops()), 1)

    def test_refused_entry_is_dropped_and_others_still_trade(self):
        for p in self.p:
            del p["state"]
        real = self.b.market_order

        def market_order(symbol, qty, side, cid):
            if symbol == "AAA":
                raise RuntimeError("asset not found")
            real(symbol, qty, side, cid)
        self.b.market_order = market_order
        for _ in range(4):
            self.go(entries=True)
        self.assertEqual([p["state"] for p in self.p], ["order rejected", "entered"])
        self.assertEqual(self.p[0]["entry_rejects"], 3)

    def test_short_past_its_stop_is_bought_back(self):
        self.p[0]["side"] = "short"
        self.entry("AAA", 10, 10, sign=-1)
        self.b.stop_error["AAA"] = "stop price must be greater than current price"
        self.go()
        o = next(o for o in self.b.orders if "-s-" in o["cid"])
        self.assertEqual((o["side"], o["type"], o["qty"]), ("buy", "market", 10))


class LateStartTests(EntryBase):
    def test_picks_already_past_their_level_are_skipped(self):
        plan = {"picks": self.p, "events": []}
        q = quiet(self.p)
        broke(q, self.p[0])                     # AAA long already above 100
        broke(q, self.p[1])                     # BBB short already below 50
        sip_bot.skip_late_breakouts(plan, q, T)
        self.assertEqual(self.p[0]["state"], "missed: broke out before the bot started")
        self.assertEqual(self.p[1]["state"], "missed: broke out before the bot started")
        self.assertNotIn("state", self.p[2])
        # a later breakout of a skipped stock does not trade; an untouched one still can
        broke(q, self.p[2])
        self.run_once(q)
        self.assertEqual([o["symbol"] for o in self.entries()], ["CCC"])


class SelectTests(unittest.TestCase):
    def test_select_ranks_filters_and_sides(self):
        bars = pd.DataFrame([
            {"symbol": "UP", "open": 10.0, "high": 10.6, "low": 9.9, "close": 10.5, "volume": 5000},
            {"symbol": "DOWN", "open": 50.0, "high": 50.1, "low": 49.0, "close": 49.2, "volume": 9000},
            {"symbol": "FLAT", "open": 30.0, "high": 30.5, "low": 29.5, "close": 30.0, "volume": 9000},
            {"symbol": "QUIET", "open": 40.0, "high": 40.5, "low": 39.9, "close": 40.4, "volume": 100},
            {"symbol": "HELD", "open": 60.0, "high": 61.0, "low": 59.0, "close": 60.9, "volume": 9000},
            {"symbol": "CHEAP", "open": 5.0, "high": 5.2, "low": 4.9, "close": 5.1, "volume": 9000},
        ])
        base = pd.Series({"UP": 1000, "DOWN": 1000, "FLAT": 1000, "QUIET": 1000, "HELD": 1000, "CHEAP": 1000})
        stats = pd.DataFrame({"prev_close": [10.2, 51, 30, 40, 60, 5], "atr": [1, 2, 1, 1, 1, 1],
                              "avg_volume": [2e6] * 6}, index=["UP", "DOWN", "FLAT", "QUIET", "HELD", "CHEAP"])
        p = sip_bot.select_stocks(bars, base, stats, exclude={"HELD"})
        self.assertEqual([(x["symbol"], x["side"], x["level"], x["rank"]) for x in p],
                         [("DOWN", "short", 49.0, 1), ("UP", "long", 10.6, 2)])
        self.assertAlmostEqual(p[0]["stop_dist"], 0.2)

    def test_size(self):
        # live settings: 1% risk, at most 20% of the account per position
        self.assertEqual(sip_bot.size(100_000, 100, 0.5), 200)   # capped by 20% position
        self.assertEqual(sip_bot.size(100_000, 20, 1.0), 1000)   # capped by 1% risk ($1,000 / $1)


class BreakevenTests(EntryBase):
    """Long AAA fills at 100.10 with a 0.50 stop (99.60): at 100.60 (+1R) the stop moves to 100.10."""

    def setUp(self):
        super().setUp()
        sip_bot.config.SIP_BREAKEVEN_R = 1.0
        self.q = quiet(self.p)
        broke(self.q, self.p[0])
        self.run_once(self.q)
        self.b.fill(PRE + "e-AAA", 100.10)
        self.run_once(self.q)                 # places the first stop at 99.60

    def stops(self):
        return [o for o in self.b.orders if "-s-" in o["cid"]]

    def test_stop_stays_until_plus_one_r(self):
        self.q["AAA"] = {"last": 100.5, "high": 100.55, "low": 100.4}
        self.run_once(self.q)
        self.assertEqual([(o["stop_price"], o["status"]) for o in self.stops()], [(99.6, "new")])

    def test_stop_moves_to_entry_at_plus_one_r(self):
        self.q["AAA"] = {"last": 100.58, "high": 100.62, "low": 100.5}
        self.run_once(self.q)
        self.assertEqual([(o["stop_price"], o["status"]) for o in self.stops()], [(99.6, "replaced"), (100.1, "new")])
        self.assertEqual(self.stops()[1]["cid"], PRE + "s-AAA-be")
        # later passes neither move it again nor add another stop
        self.run_once(self.q)
        self.run_once(self.q, entries=False)
        self.assertEqual(len(self.stops()), 2)
        self.assertIn("stop moved to breakeven", [e["event"] for e in self.plan["events"]])

    def test_short_moves_down(self):
        broke(self.q, self.p[1])               # BBB short at 50, stop distance 0.30
        self.run_once(self.q)
        self.b.fill(PRE + "e-BBB", 49.95)
        self.run_once(self.q)
        self.q["BBB"] = {"last": 49.66, "high": 49.7, "low": 49.64}   # 49.95 - 0.30 = 49.65 reached
        self.run_once(self.q)
        bbb = [o for o in self.stops() if o["symbol"] == "BBB"]
        self.assertEqual([(o["side"], o["stop_price"], o["status"]) for o in bbb],
                         [("buy", 50.25, "replaced"), ("buy", 49.95, "new")])


if __name__ == "__main__":
    unittest.main()
