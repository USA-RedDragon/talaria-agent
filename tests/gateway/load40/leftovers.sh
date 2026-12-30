set -euo pipefail
ulimit -n 8192
here=$(realpath "$(dirname "$0")")
src=$(realpath "${PYTHONPATH:?gateway checkout}")
venv=$(realpath "${VIRTUAL_ENV:?populated gateway venv}")
scratch=$(realpath "${TMPDIR:?private scratch directory}")
arm=leftovers
if [[ ${1:-} == --footprint ]]; then arm=footprint; shift; fi
exec taskset -c "${LOAD40_CPUS:-20}" bwrap --die-with-parent --unshare-all --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 \
  --ro-bind /etc /etc --proc /proc --dev /dev --bind "$scratch" /tmp \
  --ro-bind "$src" /app --ro-bind "$here" /fixture --ro-bind "$venv" /venv \
  --setenv HOME /tmp --setenv TMPDIR /tmp --setenv PATH /venv/bin:/usr/bin \
  --setenv USER fixture --setenv LOGNAME fixture --setenv LANG C.UTF-8 \
  --setenv PYTHONPATH /app --setenv PYTHONHASHSEED 529 --setenv HERMES_DISABLE_LAZY_INSTALLS 1 \
  --setenv PIP_NO_INDEX 1 --setenv UV_OFFLINE 1 --chdir /tmp \
  /venv/bin/python -B /fixture/"$arm".py "$@"
