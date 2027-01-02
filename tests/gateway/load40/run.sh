#!/bin/bash
set -euo pipefail
unset HERMES_HOME
ulimit -n 8192
here=$(realpath "$(dirname "$0")")
src=$(realpath "${1:?gateway source checkout}")
plugin=$(realpath "${2:?talaria/plugin/device checkout}")
venv=$(realpath "${3:?existing gateway venv}")
work=2147483648
tmp=1073741824
if [[ " $* " == *" --big-parent "* ]]; then
  work=3355443200
  tmp=134217728
fi
if [[ " $* " == *" --acceptance "* ]]; then work=4160749568; fi
cpus=9-16
if [[ " $* " == *" --picker "* ]]; then cpus=9-12; fi
cpus=${LOAD40_CPUS:-$cpus}
extra=()
if [[ " $* " == *" --plugins "* ]]; then
  bundle=$(realpath "${LOAD40_BUNDLE:?offline plugin bundle}")
  community=$(realpath "${LOAD40_COMMUNITY:?community plugin tree}")
  extra=(--ro-bind "$bundle/rootfs/opt/talaria-plugins" /opt/talaria-plugins
         --ro-bind "$bundle/rootfs/usr/local/bin" /install
         --ro-bind "$bundle/device/talaria" /talaria)
  for name in advanced-delegation hermes-mobile-app-connector; do
    extra+=(--ro-bind "$community/$name" "/$name")
  done
fi
exec taskset -c "$cpus" bwrap --die-with-parent --unshare-all --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 \
  --ro-bind /etc /etc --ro-bind "$here/hosts" /etc/hosts --proc /proc --dev /dev --tmpfs /run --size "$tmp" --tmpfs /tmp \
  --size "$work" --tmpfs /work --dir /work/user --dir /work/state --dir /work/files \
  --ro-bind "$src" /app --ro-bind "$here" /fixture --ro-bind "$plugin" /plugin --ro-bind "$venv" /venv \
  "${extra[@]}" --setenv LOAD40_CPUS "$cpus" --setenv HOME /work/user --setenv PATH /venv/bin:/usr/bin --setenv USER fixture --setenv LOGNAME fixture \
  --setenv LANG C.UTF-8 --setenv SHELL /bin/bash --setenv PYTHONPATH /app --setenv PYTHONHASHSEED 529 \
  --setenv HERMES_DISABLE_LAZY_INSTALLS 1 --setenv PIP_NO_INDEX 1 --setenv UV_OFFLINE 1 \
  --setenv PYTHONDONTWRITEBYTECODE 1 --setenv PYTHONUNBUFFERED 1 --chdir /work/files \
  /venv/bin/python /fixture/load.py "$(git -C "$src" rev-parse HEAD)" "$(git -C "$plugin" rev-parse HEAD)" "${@:4}"
