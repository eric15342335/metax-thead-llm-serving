#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=$PWD/.cache/quality/pd-router-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$BASE/bin"
cat > "$BASE/bin/ip" <<'EOF'
#!/usr/bin/env bash
printf '2: eth0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500\n    inet 172.20.25.40/18 brd 172.20.63.255 scope global eth0\n'
EOF
cat > "$BASE/bin/setsid" <<'EOF'
#!/usr/bin/env bash
exec "$@"
EOF
cat > "$BASE/fake-smg" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$PD_TEST_ARGS"
exec sleep 30
EOF
cat > "$BASE/fake-python" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$PD_TEST_ARGS"
exec sleep 30
EOF
chmod +x "$BASE/bin/ip" "$BASE/bin/setsid" "$BASE/fake-smg" "$BASE/fake-python"
chmod +x "$here/pd-router.sh"
export PATH="$BASE/bin:$PATH"
fails=0
check() {
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1"; diff <(echo "$3") <(echo "$2") || true; fails=$((fails + 1)); fi
}
run_smg() {
    env PD_ROUTER_BASE="$state" SMG_BIN="$BASE/fake-smg" PD_ROUTER_PYTHON="$BASE/fake-python" bash "$here/pd-router.sh" "$@"
}
run_legacy() {
    env PD_ROUTER_BASE="$state" PD_ROUTER_ENGINE=sglang_router PD_ROUTER_PYTHON="$BASE/fake-python" bash "$here/pd-router.sh" "$@"
}
wait_args() {
    local i=0
    while [ ! -s "$1" ] && [ "$i" -lt 60 ]; do sleep 0.1; i=$((i + 1)); done
}

check 'script is executable' "$(test -x "$here/pd-router.sh" && echo yes || echo no)" yes
state=$BASE/one
args=$BASE/one.args
export PD_TEST_ARGS=$args
rc=0
out=$(run_smg start 2>&1) || rc=$?
check 'start without DECODE_URLS refused' "$rc $([[ $out == *'DECODE_URLS is required'* ]] && echo named || echo unnamed)" '1 named'
rc=0; out=$(run_smg status 2>&1) || rc=$?
check 'status stopped exits nonzero and says not running' "$rc $([[ $out == *'not running'* ]] && echo named || echo unnamed)" '1 named'
rc=0; out=$(PD_ROUTER_BASE="$state" PD_ROUTER_ENGINE=bad DECODE_URLS='http://d1:8000' bash "$here/pd-router.sh" start 2>&1) || rc=$?
check 'unknown engine refused' "$rc $([[ $out == *'Unknown PD_ROUTER_ENGINE'* ]] && echo named || echo unnamed)" '1 named'

DECODE_URLS='http://172.20.14.92:8000' run_smg start > "$BASE/one.out"
wait_args "$args"
expected_smg=$(cat <<'EOF'
launch
--pd-disaggregation
--host
0.0.0.0
--port
8000
--prefill
http://172.20.25.40:8002
8998
--decode
http://172.20.14.92:8000
--prefill-policy
round_robin
--decode-policy
round_robin
--health-check-interval-secs
15
--health-check-timeout-secs
15
--health-failure-threshold
10
--cb-failure-threshold
20
--request-timeout-secs
1800
--backend
sglang
EOF
)
check 'default smg engine uses eth0 IP, :8000, round_robin and exact flags' "$(cat "$args" 2>/dev/null || true)" "$expected_smg"
check 'pidfile and logfile use the required names' "$(ls "$state/logs" 2>/dev/null | sort | tr '\n' ' ')" 'pd-router.log pd-router.pid '
rc=0; out=$(run_smg status 2>&1) || rc=$?
check 'status reports running' "$rc $([[ $out == *'pd-router running'* ]] && echo yes || echo no)" '0 yes'
pid=$(cat "$state/logs/pd-router.pid")
out=$(DECODE_URLS='http://172.20.14.92:8000' run_smg start 2>&1)
check 'second start keeps the running router' "$(cat "$state/logs/pd-router.pid") $([[ $out == *'already running'* ]] && echo yes || echo no)" "$pid yes"
run_smg stop > "$BASE/one.stop"
rc=0; out=$(run_smg status 2>&1) || rc=$?
check 'stop ends router and status exits nonzero' "$rc $([[ $out == *'not running'* ]] && echo yes || echo no)" '1 yes'
kill -0 "$pid" 2>/dev/null && gone=no || gone=yes
check 'stopped process is gone' "$gone" yes

state=$BASE/legacy
args=$BASE/legacy.args
export PD_TEST_ARGS=$args
DECODE_URLS='http://172.20.14.92:8000' run_legacy start > "$BASE/legacy.out"
wait_args "$args"
expected_legacy=$(cat <<'EOF'
-m
sglang_router.launch_router
--pd-disaggregation
--host
0.0.0.0
--port
8000
--prefill
http://172.20.25.40:8002
8998
--decode
http://172.20.14.92:8000
--prefill-policy
round_robin
--decode-policy
round_robin
--health-check-interval-secs
15
--health-check-timeout-secs
15
--health-failure-threshold
10
--cb-failure-threshold
20
--request-timeout-secs
1800
EOF
)
check 'sglang_router fallback keeps exact legacy flags' "$(cat "$args" 2>/dev/null || true)" "$expected_legacy"
run_legacy stop > "$BASE/legacy.stop"

state=$BASE/comma
args=$BASE/comma.args
export PD_TEST_ARGS=$args
PD_ROUTER_BASE=$state SMG_BIN=$BASE/fake-smg SGLANG_HOST_IP=10.20.30.40 BOOTSTRAP_PORT=9000 ROUTER_PORT=8100 PD_ROUTER_REASONING_PARSER=deepseek_v41 PD_ROUTER_TOOL_CALL_PARSER=deepseek_v41 DECODE_URLS='http://d1:8000,http://d2:8000' bash "$here/pd-router.sh" start > "$BASE/comma.out"
wait_args "$args"
mapfile -t got < "$args"
decode_pairs() { local i out=''; for i in "${!got[@]}"; do [ "${got[i]}" != --decode ] || out+="--decode ${got[i + 1]} "; done; printf '%s' "${out% }"; }
check 'two comma-separated decodes use power_of_two, SGLANG_HOST_IP, parsers and overrides' "$(val() { local i v=''; for i in "${!got[@]}"; do [ "${got[i]}" != "$1" ] || v=${got[i + 1]}; done; echo "$v"; }; printf '%s|%s|%s|%s|%s|%s|%s' "$(val --port)" "$(val --prefill)" "$(val --decode)" "$(val --decode-policy)" "$(grep -c '^--decode$' "$args")" "$(val --reasoning-parser)" "$(val --tool-call-parser)")" '8100|http://10.20.30.40:8002|http://d2:8000|power_of_two|2|deepseek_v41|deepseek_v41'
check 'comma-separated URLs are emitted as repeated --decode pairs' "$(decode_pairs)" '--decode http://d1:8000 --decode http://d2:8000'
PD_ROUTER_BASE=$state SMG_BIN=$BASE/fake-smg bash "$here/pd-router.sh" stop > "$BASE/comma.stop"

state=$BASE/space
args=$BASE/space.args
export PD_TEST_ARGS=$args
PD_ROUTER_BASE=$state SMG_BIN=$BASE/fake-smg PREFILL_URL=http://10.1.1.1:8003 SGLANG_HOST_IP=10.20.30.40 DECODE_URLS='http://d1:8000  http://d2:8000' bash "$here/pd-router.sh" start > "$BASE/space.out"
wait_args "$args"
mapfile -t got < "$args"
check 'space-separated decodes use power_of_two and explicit PREFILL_URL' "$(val() { local i v=''; for i in "${!got[@]}"; do [ "${got[i]}" != "$1" ] || v=${got[i + 1]}; done; echo "$v"; }; printf '%s|%s|%s' "$(val --prefill)" "$(val --decode-policy)" "$(val --decode)")" 'http://10.1.1.1:8003|power_of_two|http://d2:8000'
check 'space-separated URLs are emitted as repeated --decode pairs' "$(decode_pairs)" '--decode http://d1:8000 --decode http://d2:8000'
PD_ROUTER_BASE=$state SMG_BIN=$BASE/fake-smg bash "$here/pd-router.sh" stop > "$BASE/space.stop"

if [ "$fails" -ne 0 ]; then echo "$fails pd-router check(s) failed; files in $BASE"; exit 1; fi
echo "all pd-router checks passed; files in $BASE"
