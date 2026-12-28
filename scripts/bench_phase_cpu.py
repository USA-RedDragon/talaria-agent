import argparse
import json
from statistics import median, quantiles
from time import perf_counter_ns, thread_time_ns

from agent.phase_cpu import enabled, phase, snapshot


def _pair_cost(iterations, instrumented):
    start = thread_time_ns()
    if instrumented:
        for _ in range(iterations):
            with phase("benchmark.pair"):
                pass
    else:
        for _ in range(iterations):
            pass
    return (thread_time_ns() - start) / iterations


def _individual_cost(iterations):
    empty, entry, exit_ = [], [], []
    for _ in range(iterations):
        t = perf_counter_ns()
        empty.append(perf_counter_ns() - t)
        t = perf_counter_ns()
        span = phase("benchmark.individual")
        span.__enter__()
        entered = perf_counter_ns()
        span.__exit__(None, None, None)
        left = perf_counter_ns()
        entry.append(entered - t)
        exit_.append(left - entered)
    baseline = median(empty)
    return {
        name: {
            "p50_ns": median(samples) - baseline,
            "p99_ns": quantiles(samples, n=100)[98] - baseline,
        }
        for name, samples in (("entry", entry), ("exit", exit_))
    }


def main():
    parser = argparse.ArgumentParser(
        description="Measure warm phase-clock boundary cost on one pinned CPU"
    )
    parser.add_argument("--iterations", default=200_000, type=int)
    parser.add_argument("--pairs", default=7, type=int)
    args = parser.parse_args()
    if args.iterations < 100 or args.pairs < 1 or not enabled():
        parser.error(
            "need enabled counters, at least 100 iterations and at least one pair"
        )
    _pair_cost(args.iterations, True)
    pairs = []
    for _ in range(args.pairs):
        a1 = _pair_cost(args.iterations, False)
        b1 = _pair_cost(args.iterations, True)
        b2 = _pair_cost(args.iterations, True)
        a2 = _pair_cost(args.iterations, False)
        pairs += [b1 - a1, b2 - a2]
    assert snapshot()["benchmark.pair"]["count"] == args.iterations * (
        1 + args.pairs * 2
    )
    print(
        json.dumps(
            {
                "scope_thread_cpu_median_ns": median(pairs),
                "scope_thread_cpu_samples_ns": pairs,
                **_individual_cost(args.iterations),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
