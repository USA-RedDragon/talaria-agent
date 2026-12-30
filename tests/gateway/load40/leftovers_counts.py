import os
import shlex
from collections import Counter, defaultdict
from contextlib import ExitStack
from unittest.mock import patch


class Counts:
    def __init__(self, cp, chat):
        self.cp = cp
        self.chat = chat
        self.samples = defaultdict(Counter)
        self.visits = Counter()

    def caches(self):
        from tools.created_paths import cache_paths

        stats = {}
        for label, fn in (
            ("command_plan", cache_paths._command_plan),
            ("command_roots", self.cp._command_roots),
        ):
            if hasattr(fn, "cache_info"):
                stats[label] = fn.cache_info()
        ledger = self.cp._ledger(self.chat)
        plans = getattr(ledger, "plans", None)
        if plans is not None:
            stats["ledger_plans"] = plans
        return {
            f"{label}_{key}": getattr(state, key)
            for label, state in stats.items()
            for key in ("hits", "misses")
        }

    def call(self, name, fn, *args):
        from tools import terminal_tool_sudo

        self.visits[name] += 1
        totals = self.samples[name]
        before = self.caches()
        with ExitStack() as stack:

            def measure(module, method, key, units=None):
                real = getattr(module, method)

                def record(*a, **kw):
                    totals[key] += 1
                    result = real(*a, **kw)
                    if units:
                        totals[units[0]] += units[1](a, result)
                    return result

                stack.enter_context(patch.object(module, method, record))

            measure(os, "stat", "os_stat")
            measure(shlex.shlex, "__init__", "lexers")
            measure(
                shlex.shlex,
                "get_token",
                "get_token",
                ("tokens", lambda a, r: r != a[0].eof),
            )
            measure(
                self.cp,
                "stat_paths",
                "stat_calls",
                ("stat_paths", lambda a, r: len(a[1])),
            )
            measure(
                terminal_tool_sudo,
                "_rewrite_compound_background",
                "rewrites",
                ("rewrite_chars", lambda a, r: len(a[0])),
            )
            result = fn(*args)
        for key, value in self.caches().items():
            totals[key] += value - before.get(key, 0)
        return result

    def report(self):
        report = {}
        for name, totals in self.samples.items():
            count = self.visits[name]
            rates = {}
            for key in ("command_roots", "command_plan", "ledger_plans"):
                hits = totals[f"{key}_hits"]
                calls = hits + totals[f"{key}_misses"]
                if calls:
                    rates[key] = hits / calls
            report[name] = dict(
                count=count,
                per_visit={k: v / count for k, v in totals.items()},
                hit_rates=rates,
            )
        return report
