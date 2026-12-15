#!/usr/bin/env bash
# Move finished logs off C550 servers to this PC, and delete each from its server only once the local
# copy has the server's size. Two groups, in /root/deepseek-w8a8 on the server:
#   log-archive/*.zst.gpg  encrypted request logs (lib/log-archive.sh) -> .private/chat-logs/log-archive/
#   logs/sglang-*.log      SGLang server logs                         -> .private/c550-server-logs/sglang/
# Run on the PC in Git Bash, with the ssh agent that holds the key:
#   serve/c550/pull-server-logs.sh [--apply] PORT...
# Without --apply it only lists what it would do. In each group it leaves the newest file and any
# changed in the last 90 minutes (still being written), never overwrites a local file, and keeps both
# copies when a local file of another size is in the way. Copies go through lib/xfer.sh pull.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(cd "$here/../.." && pwd)
export SSH_AUTH_SOCK=/tmp/zjc-agent.sock # set before xfer.sh picks the ssh program from it
# shellcheck source=../../lib/xfer.sh
. "$ws/lib/xfer.sh" # SERVER, SSH, log, die
BASE=/root/deepseek-w8a8
MIN_AGE=5400 # seconds since the last change
# DIR NAME: the server's clock, then "SIZE MTIME PATH" for each file matching NAME directly in DIR.
LIST='date +%s; [ -d "$1" ] && find "$1" -maxdepth 1 -type f -name "$2" -exec stat -c "%s %Y %n" {} + || true'
# Delete one exact path, only while it still has the size of the local copy.
DELETE='fuser -s -- "$1" 2>/dev/null; [ $? -eq 1 ] && [ "$(stat -c "%s %Y" -- "$1")" = "$2 $3" ] && rm -- "$1"'

remote() {
    "$SSH" -T -p "$port" -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=20 \
        -o ClearAllForwardings=yes "$SERVER" "bash -c $(printf %q "$1")$(printf ' %q' _ "${@:2}")" < /dev/null
}

# group LABEL DIR FIND_NAME KEEP_REGEX LOCAL: move one group of one server (port in $port).
# FIND_NAME lists the files; those not matching KEEP_REGEX are only reported.
group() {
    local label=$1 dir=$2 keep=$4 dest=$5 out now newest line size mtime path name target lsize lmtime reason
    local moved=0 mbytes=0 already=0 excluded=0 refused=0 deleted=0 total
    local files=() others=()
    log "== port $port, $label: $dir"
    out=$(remote "$LIST" "$dir" "$3") || { log "ERROR: cannot list $dir on port $port"; return 1; }
    now=$(head -n 1 <<< "$out")
    mapfile -t files < <(tail -n +2 <<< "$out" | grep -E "$keep" | sort -k2,2n -k3)
    mapfile -t others < <(tail -n +2 <<< "$out" | grep -vE "$keep" || true)
    total=${#files[@]}
    newest=
    [ "$total" -eq 0 ] || newest=${files[total - 1]}
    for line in "${files[@]}"; do
        read -r size mtime path <<< "$line"
        name=${path##*/}
        [ "$path" = "$dir/$name" ] || { log "REFUSED $path: not directly in $dir"; refused=$((refused + 1)); continue; }
        target=$dest/$name
        if [ "$line" = "$newest" ]; then reason="newest file"
        elif [ $((now - mtime)) -lt "$MIN_AGE" ]; then reason="changed $(((now - mtime) / 60)) min ago"
        else reason=; fi
        if [ -n "$reason" ]; then
            log "excluded $name ($size bytes): $reason"; excluded=$((excluded + 1)); continue
        fi
        case $name in *[!A-Za-z0-9._-]*)
            log "REFUSED $name: unexpected characters in the name"; refused=$((refused + 1)); continue ;;
        esac
        if [ -e "$target" ]; then
            lsize=$(stat -c %s -- "$target")
            lmtime=$(stat -c %Y -- "$target")
            if [ "$lsize" != "$size" ] || [ "$lmtime" != "$mtime" ]; then
                log "REFUSED $name: local copy $lsize bytes, mtime $lmtime; server $size bytes, mtime $mtime; both kept"
                refused=$((refused + 1)); continue
            fi
            already=$((already + 1))
            [ "$APPLY" = 1 ] || { log "would delete $name ($size bytes): already local"; continue; }
        elif [ "$APPLY" = 0 ]; then
            log "would move $name ($size bytes)"; moved=$((moved + 1)); mbytes=$((mbytes + size)); continue
        else
            if ! PORT=$port bash "$ws/lib/xfer.sh" pull "$path" "$target" < /dev/null; then
                log "REFUSED $name: xfer.sh pull failed; server copy kept"; refused=$((refused + 1)); continue
            fi
            moved=$((moved + 1)); mbytes=$((mbytes + size))
        fi
        lsize=$(stat -c %s -- "$target" 2> /dev/null || echo missing)
        lmtime=$(stat -c %Y -- "$target" 2> /dev/null || echo missing)
        if [ "$lsize" = "$size" ] && [ "$lmtime" = "$mtime" ] && remote "$DELETE" "$path" "$size" "$mtime"; then
            log "deleted $port:$path ($size bytes, verified local copy $target)"; deleted=$((deleted + 1))
        else
            log "REFUSED $name: local size $lsize or the server copy changed; server copy kept"
            refused=$((refused + 1))
        fi
    done
    [ ${#others[@]} -eq 0 ] || { log "other $3 files in $dir, left alone:"; printf '  %s\n' "${others[@]}"; }
    if [ "$APPLY" = 1 ]; then
        log "SUMMARY port $port $label: moved $moved ($mbytes bytes), already local $already, excluded $excluded," \
            "refused $refused, remaining on server $((total - deleted)) + ${#others[@]} other"
    else
        log "SUMMARY port $port $label (dry run): would move $moved ($mbytes bytes), already local $already," \
            "excluded $excluded, refused $refused, on server $total + ${#others[@]} other"
    fi
}

APPLY=0
ports=()
for a in "$@"; do
    case $a in
        --apply) APPLY=1 ;;
        *[!0-9]* | '') sed -n '2,10s/^# \{0,1\}//p' "$0"; exit 2 ;;
        *) ports+=("$a") ;;
    esac
done
[ ${#ports[@]} -gt 0 ] || { sed -n '2,10s/^# \{0,1\}//p' "$0"; exit 2; }
[ -n "$SERVER" ] || die "Set SERVER=user@host in server.env (copy server.env.example) or the environment"
rc=0
for port in "${ports[@]}"; do
    group archives "$BASE/log-archive" '*.gpg' '\.zst\.gpg$' "$ws/.private/chat-logs/log-archive" || rc=1
    group sglang-logs "$BASE/logs" 'sglang-*.log' '/sglang-[^/]*\.log$' "$ws/.private/c550-server-logs/sglang" || rc=1
done
exit "$rc"
