set -euo pipefail
ulimit -n 8192
root=$(realpath "$(dirname "$0")/../../../..")
scratch=$(realpath -m "$1")
shift
mkdir -p "$scratch"/{tmp,home}
export TMPDIR="$scratch/tmp"
exec taskset -c 17-20 unshare --user --map-current-user --keep-caps --net bash -ec '
ip link set lo up
exec setpriv --inh-caps=-all --ambient-caps=-all --no-new-privs bwrap "$@"
' _ --die-with-parent --unshare-pid --unshare-ipc --unshare-uts --clearenv \
 --ro-bind-try "${DIRECTSDK_DIR:-$HOME/.cache/hx-sdk181/tree/claude-subscription-directsdk}" /directsdk \
 --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 \
 --ro-bind /etc/ssl /etc/ssl --ro-bind /etc/ca-certificates /etc/ca-certificates --ro-bind /etc/hosts /etc/hosts \
 --proc /proc --dev /dev --tmpfs /dev/shm --ro-bind "$root" /src \
 --ro-bind "${TALARIA_DIR:-$HOME/Projects/talaria}/plugin" /plugin --ro-bind "${TALARIA_DIR:-$HOME/Projects/talaria}/plugins" /plugins \
 --ro-bind "${VENV_DIR:-$HOME/.cache/hx-hpatch/venv-main}" /venv --bind "$scratch" /w --bind "$scratch/tmp" /tmp \
 --setenv PATH /venv/bin:/usr/bin --setenv HOME /w/home --setenv USER replay --setenv LOGNAME replay \
 --setenv LANG C.UTF-8 --setenv TMPDIR /tmp --setenv PYTHONDONTWRITEBYTECODE 1 --setenv PYTHONUNBUFFERED 1 \
 --setenv PYTHONPATH /src:/plugin:/plugins:/src/tests/gateway/fixtures/calibration --chdir /src /venv/bin/python "$@"
