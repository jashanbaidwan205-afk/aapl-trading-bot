"""Tests for small_bot.py (the separate $1,000 bot) with a fake broker: no network, no orders."""
import sys
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import small_bot  # noqa: E402

NY = ZoneInfo("America/New_York")
DAY = "2026-11-19"
T = datetime(2026, 11, 19, 9, 36, tzinfo=NY)
PRE = small_bot.prefix(DAY)


class FakeBroker:
    def __init__(self, equity=1_000.0, fractionable=True):
        self.equity, self.frac = equity, fractionable
        self.orders, self.pos = [], {}
        self.past = []      # filled orders from earlier days

    def account(self):
        return {"equity": self.equity, "cash": self.equity}

    def positions(self):
        return dict(self.pos)

    def orders_today(self, since):
        return [dict(o) for o in self.orders]

    def order_history(self, since):
        return [dict(o) for o in self.past + self.orders if o["filled_qty"] > 0]

    def asset(self, symbol):
        return {"tradable": True, "shortable": False, "easy_to_borrow": False, "fractionable": self.frac}

    def stop_order(self, symbol, qty, side, stop_price, cid):
        self.orders.append({"id": cid, "cid": cid, "symbol": symbol, "side": side, "type": "stop", "status": "new",
                            "qty": qty, "filled_qty": 0.0, "filled_avg_price": None, "stop_price": round(stop_price, 2)})

    def move_stop(self, oid, stop_price, cid):
        old = next(o for o in self.orders if o["id"] == oid)
        old["status"] = "replaced"
        self.orders.append(dict(old, id=cid, cid=cid, status="new", stop_price=round(stop_price, 2)))

    def market_order(self, symbol, qty, side, cid):
        o = {"id": cid, "cid": cid, "symbol": symbol, "side": side, "type": "market", "status": "new",
             "qty": qty, "filled_qty": 0.0, "filled_avg_price": None, "stop_price": None}
        self.orders.append(o)
        if "-x-" in cid:
            o.update(status="filled", filled_qty=qty)
            self.pos.pop(symbol, None)

    def cancel(self, oid):
        for o in self.orders:
            if o["id"] == oid:
                o["status"] = "canceled"

    def fill(self, cid, price):
        o = next(o for o in self.orders if o["cid"].startswith(cid))
        o.update(status="filled", filled_qty=o["qty"], filled_avg_price=price)
        self.pos[o["symbol"]] = {"qty": float(o["qty"]), "market_value": o["qty"] * price, "avg_entry_price": price}


def pick(sym="AAA", level=300.0, dist=0.5, rank=1, side="long"):
    return {"symbol": sym, "side": side, "level": level, "stop_dist": dist, "rank": rank, "rvol": 5.0, "atr": dist * 10}


class SizeTests(unittest.TestCase):
    def test_fractional_size_is_20_percent(self):
        self.assertAlmostEqual(small_bot.size(1_000, 300, 0.5), 0.6666)          # $200 / $300
        self.assertAlmostEqual(small_bot.size(1_000, 20, 1.0), 10.0)             # 1% risk: $10 / $1 = 10 shares ($200)

    def test_whole_shares_when_not_fractionable(self):
        self.assertEqual(small_bot.size(1_000, 300, 0.5, fractional=False), 0)
        self.assertEqual(small_bot.size(1_000, 60, 0.3, fractional=False), 3)

    def test_long_only_keeps_ranks(self):
        ps = [pick("A", rank=1), pick("B", rank=2, side="short"), pick("C", rank=3)]
        self.assertEqual([(p["symbol"], p["rank"]) for p in small_bot.long_only(ps)], [("A", 1), ("C", 3)])


class TradeTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"events": []}

    def run_once(self, b, picks, quotes, entries=True):
        small_bot.manage(b, picks, DAY, T, T, entries, self.plan, quotes=quotes)

    def test_breakout_buys_a_fraction_and_protects_it(self):
        b, ps = FakeBroker(), [pick()]
        q = {"AAA": {"last": 300.2, "high": 300.3, "low": 299.9}}
        self.run_once(b, ps, q)
        entry = [o for o in b.orders if "-e-" in o["cid"]][0]
        self.assertAlmostEqual(entry["qty"], 0.6662)                             # $200 / $300.20
        b.fill(PRE + "e-AAA", 300.25)
        self.run_once(b, ps, q)
        stop = [o for o in b.orders if "-s-" in o["cid"]][0]
        self.assertEqual((stop["side"], stop["qty"], stop["stop_price"]), ("sell", 0.6662, 299.75))

    def test_expensive_stock_skipped_when_not_fractionable(self):
        b, ps = FakeBroker(fractionable=False), [pick()]
        self.run_once(b, ps, {"AAA": {"last": 300.2, "high": 300.3, "low": 299.9}})
        self.assertEqual([o for o in b.orders if "-e-" in o["cid"]], [])
        self.assertEqual(ps[0]["state"], "too small")
        self.assertIn("not fractionable", self.plan["events"][-1]["event"])

    def test_breakeven_move_keeps_the_fraction(self):
        b, ps = FakeBroker(), [pick()]
        q = {"AAA": {"last": 300.2, "high": 300.3, "low": 299.9}}
        self.run_once(b, ps, q)
        b.fill(PRE + "e-AAA", 300.25)
        self.run_once(b, ps, q)
        q["AAA"] = {"last": 300.7, "high": 300.8, "low": 300.6}                  # +1R = 300.75
        self.run_once(b, ps, q)
        new = [o for o in b.orders if o["cid"].endswith("-be")][0]
        self.assertEqual((new["qty"], new["stop_price"]), (0.6662, 300.25))

    def test_end_of_day_sells_the_exact_fraction(self):
        b, ps = FakeBroker(), [pick()]
        self.run_once(b, ps, {"AAA": {"last": 300.2, "high": 300.3, "low": 299.9}})
        b.fill(PRE + "e-AAA", 300.25)
        small_bot.flatten(b, DAY, T, self.plan, T)
        x = [o for o in b.orders if "-x-" in o["cid"]][0]
        self.assertEqual((x["side"], x["qty"]), ("sell", 0.6662))

    def test_orders_are_named_sml(self):
        self.assertTrue(PRE.startswith("sml-"))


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
        reserved = any(o["symbol"] == symbol and o["status"] in small_bot.WORKING_STATUSES for o in self.orders)
        if "-x-" in cid and (reserved or symbol in self.broken):
            self.rejected.append(symbol)
            raise RuntimeError("insufficient qty available for order")
        super().market_order(symbol, qty, side, cid)


def past(symbol, side, qty, cid="sml-20261110-e-"):
    return {"cid": cid + symbol, "symbol": symbol, "side": side, "filled_qty": float(qty)}


def held(qty):
    return {"qty": float(qty), "market_value": qty * 10.0, "avg_entry_price": 10.0}


class FlattenTests(unittest.TestCase):
    def setUp(self):
        self.b, self.plan = SlowBroker(), {"events": []}
        self._wait, small_bot.FLATTEN_ROUND_SECONDS = small_bot.FLATTEN_ROUND_SECONDS, 0

    def tearDown(self):
        small_bot.FLATTEN_ROUND_SECONDS = self._wait

    def open_today(self, sym, side="buy", qty=73):
        cid = PRE + "e-" + sym
        self.b.market_order(sym, qty, side, cid)
        self.b.fill(cid, 10.0)
        self.b.stop_order(sym, qty, "sell" if side == "buy" else "buy", 9.0, PRE + "s-" + sym)

    def flatten(self, seconds=5):
        return small_bot.flatten(self.b, DAY, T, self.plan, T, deadline=small_bot.now_ny() + small_bot.timedelta(seconds=seconds))

    def closes(self):
        return {o["symbol"]: (o["side"], o["qty"]) for o in self.b.orders if "-x-" in o["cid"]}

    def test_waits_for_the_cancel_to_be_confirmed(self):
        self.open_today("ITW", qty=0.702)
        self.open_today("KEY", qty=4)
        self.assertEqual(self.flatten(), {})
        self.assertEqual(self.b.rejected, [])
        self.assertEqual(self.closes(), {"ITW": ("sell", 0.702), "KEY": ("sell", 4)})
        self.assertEqual(self.b.pos, {})

    def test_one_failure_does_not_stop_the_rest_and_is_reported(self):
        for s in ("AAA", "BBB", "CCC"):
            self.open_today(s)
        self.b.broken = {"AAA"}
        self.assertEqual(self.flatten(0.2), {"AAA": 73})
        self.assertEqual(set(self.b.pos), {"AAA"})
        self.assertGreater(len(self.b.rejected), 1)   # it kept trying

    def test_closes_leftovers_from_earlier_days(self):
        self.b.past = [past("DASH", "buy", 120), past("LYB", "buy", 3.9706), past("LYB", "sell", 1, "sml-20261110-s-")]
        self.b.pos = {"DASH": held(120), "LYB": held(2.9706)}
        self.assertEqual(self.flatten(), {})
        self.assertEqual(self.closes(), {"DASH": ("sell", 120), "LYB": ("sell", 2.9706)})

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


class SafetyTests(unittest.TestCase):
    def test_refuses_an_account_over_the_limit(self):
        made = []

        class Big(FakeBroker):
            def __init__(self, key, secret, dry):
                super().__init__(equity=100_000.0)
                made.append(self)

            def clock(self):
                raise AssertionError("should not get this far")

        real_broker, real_keys = small_bot.Broker, small_bot.keys
        small_bot.Broker, small_bot.keys = Big, (lambda: ("k", "s"))
        try:
            small_bot.run("day", dry_run=True)
        finally:
            small_bot.Broker, small_bot.keys = real_broker, real_keys
        self.assertEqual(made[0].orders, [])



class HistoryTests(unittest.TestCase):
    def test_record_day_adds_and_replaces(self):
        plan = {"date": DAY, "equity_at_start": 1000.0, "dry_run": False,
                "events": [{"event": "entry filled"}, {"event": "entry filled"}, {"event": "stop moved to breakeven"}]}
        h = small_bot.record_day([{"date": "2026-11-18", "equity_end": 1000.0}], plan, 1012.345)
        self.assertEqual(h[-1], {"date": DAY, "equity_start": 1000.0, "equity_end": 1012.35, "entries": 2,
                                 "stops_moved": 1, "dry_run": False, "pnl": 12.35})
        h2 = small_bot.record_day(h, plan, 1005.0)                 # the same day again replaces its row
        self.assertEqual([r["date"] for r in h2], ["2026-11-18", DAY])
        self.assertEqual(h2[-1]["pnl"], 5.0)


if __name__ == "__main__":
    unittest.main()
