#!/usr/bin/env bash
# Run one shard of the Talaria test list, each file in its own pytest process.
#
#   scripts/ci/run_talaria_tests.sh [shard/shards]
#
# The list is .github/talaria-tests.txt plus all SQLite tests. A file that fails and is named in
# .github/known-failures.txt (it fails on upstream's own tree too) is reported but does not fail the
# run. WORKERS is the number of parallel processes (default: the CPUs); FILE_TIMEOUT is seconds per file.
set -uo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$root"
shard=${1:-1/1}
index=${shard%/*}
count=${shard#*/}
python=${PYTHON:-$root/.venv/bin/python}
out=${RUNNER_TEMP:-$(mktemp -d)}/talaria-tests
mkdir -p "$out"
rm -f "$out"/*.log "$out"/summary

export TZ=UTC LANG=C.UTF-8 PYTHONHASHSEED=0
export OPENROUTER_API_KEY= OPENAI_API_KEY= NOUS_API_KEY= ANTHROPIC_API_KEY=

run_one() {
  local f=$1 log
  log=$out/$(echo "$f" | tr '/:' '__').log
  timeout "${FILE_TIMEOUT:-900}" "$python" -m pytest -q -rf -p no:cacheprovider "$f" >"$log" 2>&1
  echo "$? $f"
}
export -f run_one
export python out

# A schema migration affects every store. Discover the whole SQLite suite on each
# checkout; deduplicate before sharding, including files already in the curated list.
git ls-files -- ':(glob)tests/persistence_sqlite/**/test_*.py' ':(glob)tests/persistence_sqlite/**/*_test.py' >"$out/sqlite" || exit 1
[[ -s "$out/sqlite" ]] || { echo 'No SQLite tests found' >&2; exit 1; }
awk -v i="$index" -v n="$count" '!/^#/ && NF && !seen[$0]++ && ++file % n == i % n' .github/talaria-tests.txt "$out/sqlite" |
  xargs -P "${WORKERS:-$(nproc)}" -I{} bash -c 'run_one {}' >"$out/summary" || exit 1

# A file that failed under the load of the parallel run gets one more try on its own; a real failure
# fails again.
while read -r rc f; do
  [ "$rc" = 0 ] && continue
  log=$out/$(echo "$f" | tr '/:' '__').log
  timeout "${FILE_TIMEOUT:-900}" "$python" -m pytest -q -rf -p no:cacheprovider "$f" >"$log.retry" 2>&1 && {
    echo "::warning file=$f::passed on its own after failing in the parallel run"
    sed -i "s|^[0-9]* $f\$|0 $f|" "$out/summary"
  }
done < <(cat "$out/summary")

sort -k2 "$out/summary"
bad=0
while read -r rc f; do
  [ "$rc" = 0 ] && continue
  [ "$rc" = 5 ] && continue # pytest collected nothing (a helper module, or a file of skipped cases)
  if grep -qxF "$f" .github/known-failures.txt 2>/dev/null; then
    echo "::warning file=$f::fails on upstream too (known failure)"
    continue
  fi
  echo "::error file=$f::failed (exit $rc)"
  tail -n 40 "$out/$(echo "$f" | tr '/:' '__').log"
  bad=1
done <"$out/summary"
echo "$(wc -l <"$out/summary") files in shard $shard"
exit $bad
