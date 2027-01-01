#!/usr/bin/env bash
set -euo pipefail

PROXY_HOST="127.0.0.1"
PROXY_PORT="7897"
CHECK_ONLY=0

usage() {
    cat <<'EOF'
Configure a loopback HTTP proxy for a remote VS Code Server / Codex session.

Usage:
  bash setup_codex_proxy.sh [--host HOST] [--port PORT] [--check-only]

Defaults:
  --host 127.0.0.1
  --port 7897

The script checks the TCP listener and OpenAI auth endpoint, reports TUN
availability, and idempotently updates the current user's ~/.bashrc.
It does not install or start a proxy, change firewall rules, or enable TUN.
EOF
}

while (($#)); do
    case "$1" in
        --host)
            (($# >= 2)) || { echo "Missing value for --host" >&2; exit 2; }
            PROXY_HOST=$2
            shift 2
            ;;
        --port)
            (($# >= 2)) || { echo "Missing value for --port" >&2; exit 2; }
            PROXY_PORT=$2
            shift 2
            ;;
        --check-only)
            CHECK_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "$PROXY_HOST" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]]; then
    echo "Invalid --host. Use a hostname or IPv4 address (IPv6 is not supported)." >&2
    exit 2
fi
if [[ ! "$PROXY_PORT" =~ ^[0-9]{1,5}$ ]] || ((10#$PROXY_PORT < 1 || 10#$PROXY_PORT > 65535)); then
    echo "Invalid --port. Use a TCP port from 1 to 65535." >&2
    exit 2
fi

for command_name in python3 curl; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        echo "Required command not found: $command_name" >&2
        exit 2
    fi
done

PROXY_URL="http://${PROXY_HOST}:${PROXY_PORT}"

if ! python3 - "$PROXY_HOST" "$PROXY_PORT" <<'PY'
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
try:
    with socket.create_connection((host, port), timeout=4):
        print(f"TCP listener reachable at {host}:{port}")
except OSError as error:
    print(f"No TCP listener at {host}:{port}: {error}", file=sys.stderr)
    raise SystemExit(1)
PY
then
    echo "Start the proxy on this host or establish an SSH RemoteForward, then retry." >&2
    exit 1
fi

if [[ -c /dev/net/tun ]]; then
    echo "TUN device: present (/dev/net/tun)"
else
    echo "TUN device: absent; this is not required for Codex when HTTP proxying works."
fi
python3 - <<'PY'
status = {}
with open("/proc/self/status", encoding="ascii") as stream:
    for line in stream:
        if line.startswith(("CapEff:", "CapBnd:")):
            key, value = line.split()
            status[key[:-1]] = int(value, 16)
cap_net_admin = 1 << 12
print("CAP_NET_ADMIN effective:", "yes" if status.get("CapEff", 0) & cap_net_admin else "no")
if not status.get("CapBnd", 0) & cap_net_admin:
    print("CAP_NET_ADMIN is not available in this process's capability bounding set.")
PY

BASHRC="${HOME:?HOME must be set}/.bashrc"
if ((CHECK_ONLY)); then
    echo "Check-only: ~/.bashrc was not changed."
else
    python3 - "$BASHRC" "$PROXY_URL" <<'PY'
import os
import stat
import sys
import tempfile
from pathlib import Path

path = Path(sys.argv[1])
proxy_url = sys.argv[2]
begin = "# >>> setup_codex_proxy.sh managed block >>>"
end = "# <<< setup_codex_proxy.sh managed block <<<"
block = f'''{begin}
export HTTP_PROXY="{proxy_url}"
export HTTPS_PROXY="{proxy_url}"
export ALL_PROXY="{proxy_url}"
export http_proxy="{proxy_url}"
export https_proxy="{proxy_url}"
export all_proxy="{proxy_url}"
_codex_proxy_no_proxy="${{NO_PROXY:-${{no_proxy:-}}}}"
case ",${{_codex_proxy_no_proxy}}," in
  *,localhost,*) ;;
  *) _codex_proxy_no_proxy="${{_codex_proxy_no_proxy:+${{_codex_proxy_no_proxy}},}}localhost" ;;
esac
case ",${{_codex_proxy_no_proxy}}," in
  *,127.0.0.1,*) ;;
  *) _codex_proxy_no_proxy="${{_codex_proxy_no_proxy:+${{_codex_proxy_no_proxy}},}}127.0.0.1" ;;
esac
case ",${{_codex_proxy_no_proxy}}," in
  *,::1,*) ;;
  *) _codex_proxy_no_proxy="${{_codex_proxy_no_proxy:+${{_codex_proxy_no_proxy}},}}::1" ;;
esac
export NO_PROXY="$_codex_proxy_no_proxy"
export no_proxy="$_codex_proxy_no_proxy"
unset _codex_proxy_no_proxy
{end}'''

if path.is_symlink():
    raise SystemExit(f"Refusing to replace symlink: {path}")
if path.exists():
    original = path.read_text(encoding="utf-8")
    mode = stat.S_IMODE(path.stat().st_mode)
else:
    original = ""
    mode = 0o600

has_begin = begin in original
has_end = end in original
if has_begin != has_end or original.count(begin) > 1 or original.count(end) > 1:
    raise SystemExit(f"Incomplete or duplicate managed block in {path}; edit it manually.")

if has_begin:
    start = original.index(begin)
    finish = original.index(end, start) + len(end)
    updated = original[:start] + block + original[finish:]
    changed = updated != original
else:
    updated = original
    if updated and not updated.endswith("\n"):
        updated += "\n"
    updated += ("\n" if updated else "") + block + "\n"
    changed = True

if not changed:
    print(f"Proxy block already up to date in {path}")
    raise SystemExit(0)

path.parent.mkdir(parents=True, exist_ok=True)
fd, temp_name = tempfile.mkstemp(prefix=".setup-codex-proxy-", dir=path.parent)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(updated)
    os.replace(temp_name, path)
except BaseException:
    try:
        os.unlink(temp_name)
    except FileNotFoundError:
        pass
    raise
print(f"Updated proxy environment block in {path}")
PY
fi

set +e
HTTP_CODE=$(curl --silent --show-error --noproxy "" --proxy "$PROXY_URL" \
    --retry 1 --retry-all-errors --retry-delay 2 \
    --connect-timeout 10 --max-time 25 \
    --output /dev/null --write-out '%{http_code}' \
    https://auth.openai.com/)
CURL_STATUS=$?
set -e

if ((CURL_STATUS != 0)); then
    echo "OpenAI auth connectivity test failed through $PROXY_URL (curl exit $CURL_STATUS)." >&2
    echo "Check the proxy route, DNS, TLS, and outbound access before retrying Codex." >&2
    exit 1
fi

if [[ "$HTTP_CODE" =~ ^[23][0-9][0-9]$ ]]; then
    echo "OpenAI auth domain reachable through proxy: HTTP $HTTP_CODE"
else
    echo "Proxy responded, but auth.openai.com returned HTTP $HTTP_CODE." >&2
    echo "A 403 may indicate a region, account, or provider restriction; network reachability alone cannot clear it." >&2
    exit 1
fi

if ((!CHECK_ONLY)); then
    cat <<'EOF'
Configuration is ready. Save work, then restart the remote VS Code Server
(Remote-SSH: Kill VS Code Server on Host...) and reconnect so its extension
host and Codex child process inherit these variables. A window reload alone
may keep the old server environment.
EOF
fi
