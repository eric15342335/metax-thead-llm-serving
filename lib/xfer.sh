#!/usr/bin/env bash
# Copy a file or folder between this PC and the server; resumes broken copies, checks size and time.
# Run in Git Bash with the instance's current SSH port (it changes whenever it is restarted):
#   PORT=<ssh-port> ./xfer.sh push LOCAL REMOTE [--replace]     PC -> server
#   PORT=<ssh-port> ./xfer.sh pull REMOTE LOCAL [--replace]     server -> PC
# The second path is the exact path of the copy, not a folder to put it in. REMOTE is absolute.
# A different file already at a copy path is reported and left alone; --replace renames it to
# NAME.old-STAMP first. Nothing is deleted. Up to 10 rounds, waiting 30 s longer each round.
# SERVER (user@host, required) and FORBIDDEN (a server folder never to read or write) come from
# the workspace's server.env (see server.env.example; SERVER_ENV names another file) or the
# environment. SSH= the ssh program, by default
# Windows OpenSSH, because Git's ssh cannot run the Windows ProxyCommand in ~/.ssh/config.
# About 3 SSH connections per copy; each asks for the key passphrase unless an agent holds it.
set -euo pipefail

SERVER_ENV=${SERVER_ENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/server.env}
# shellcheck source=/dev/null
if [ -r "$SERVER_ENV" ]; then . "$SERVER_ENV"; fi
SERVER=${SERVER:-}
PORT=${PORT:-}
if [ -z "${SSH:-}" ]; then
    SSH=ssh
    if [ -x /c/Windows/System32/OpenSSH/ssh.exe ]; then SSH=/c/Windows/System32/OpenSSH/ssh.exe; fi
    # Windows OpenSSH reaches an agent only through a named pipe. Given a Unix-socket agent, the one
    # Git Bash's ssh-agent creates, it opens the path as an ordinary file and writes the agent request
    # into it: the socket is replaced by a 894-byte regular file and every client, this script's own
    # later connections included, then fails with "Bad file descriptor". Git's ssh does speak to it,
    # at the cost of the ProxyCommand hosts above, so prefer it whenever such an agent is in use.
    if [ -n "${SSH_AUTH_SOCK:-}" ] && [[ $SSH_AUTH_SOCK != *'\pipe\'* ]]; then SSH=ssh; fi
fi
ROUNDS=${ROUNDS:-10}
FORBIDDEN=${FORBIDDEN:-}
STAMP=$(date +%Y%m%d-%H%M%S)
REPLACE=0
FROM=() # source path of each file
TO=()   # target path of each file
declare -A S_SIZE=() S_TIME=() T_SIZE=() T_TIME=()

# Shell snippets that run the same way in Git Bash and on the server.
# STAT: "SIZE<TAB>MTIME<TAB>PATH" for each file path on stdin; a folder gives "dir<TAB>-<TAB>PATH".
STAT='while IFS= read -r f; do
    if [ -d "$f" ]; then printf "dir\t-\t%s\n" "$f"
    elif [ -f "$f" ]; then printf "%s\t%s\t%s\n" "$(stat -L -c %s -- "$f")" "$(stat -L -c %Y -- "$f")" "$f"
    fi
done'
# FILES ROOT: ROOT itself when it is a file, otherwise every file below it.
FILES='if [ -d "$1" ]; then find "$1" -type f; elif [ -e "$1" ]; then printf "%s\n" "$1"; fi'
# ASIDE STAMP: rename each path on stdin to PATH.old-STAMP, never over an existing file.
ASIDE='while IFS= read -r f; do
    n=$f.old-$1 i=1
    while [ -e "$n" ]; do n=$f.old-$1.$i i=$((i + 1)); done
    if mv -n -- "$f" "$n" && [ ! -e "$f" ]; then echo "renamed $f -> $n"; else echo "FAILED $f"; fi
done'

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

set_mode() {
    MODE=$1
    if [ "$MODE" = push ]; then SRC_SIDE=pc DST_SIDE=server; else SRC_SIDE=server DST_SIDE=pc; fi
}

# on SIDE SNIPPET ARGS...: run a snippet in Git Bash ("pc") or on the server; stdin is passed on.
on() {
    local side=$1 snippet=$2
    shift 2
    if [ "$side" = pc ]; then
        bash -c "$snippet" _ "$@"
    else
        "$SSH" -T -p "$PORT" -o ClearAllForwardings=yes "$SERVER" \
            "bash -c $(printf %q "$snippet")$(printf ' %q' _ "$@")"
    fi
}

# capture VAR INPUT SIDE SNIPPET ARGS...: put the output in VAR; retry failed connections.
capture() {
    local -n capture_out=$1
    local input=$2 try text
    shift 2
    for ((try = 1; ; try++)); do
        if text=$(on "$@" <<< "$input"); then
            capture_out=$text
            return 0
        fi
        [ "$try" -lt "$ROUNDS" ] || return 1
        log "Connection failed (try $try of $ROUNDS); trying again in $((try * 30))s"
        sleep $((try * 30))
    done
}

# read_list SIZES TIMES TEXT: fill two arrays, keyed by path, from STAT output.
read_list() {
    local -n sizes=$1 times=$2
    local size time path
    sizes=()
    times=()
    while IFS=$'\t' read -r size time path; do
        if [[ $size =~ ^([0-9]+|dir)$ ]]; then
            sizes["$path"]=$size
            times["$path"]=$time
        fi
    done <<< "$3"
}

# expand ROOT DEST: one FROM/TO pair per file of ROOT, with DEST mirroring ROOT.
expand() {
    local root=${1%/} dest=${2%/} listing path
    capture listing '' "$SRC_SIDE" "$FILES | $STAT" "$root" || die "Cannot reach the server"
    read_list S_SIZE S_TIME "$listing"
    [ ${#S_SIZE[@]} -gt 0 ] || die "Nothing to copy: $root is missing or has no files"
    while IFS= read -r path; do
        FROM+=("$path")
        if [ "$path" = "$root" ]; then TO+=("$dest"); else TO+=("$dest/${path#"$root"/}"); fi
    done < <(printf '%s\n' "${!S_SIZE[@]}" | sort)
}

# list_sources: size and time of the FROM files, for callers that fill FROM/TO themselves.
list_sources() {
    local listing path
    capture listing "$(printf '%s\n' "${FROM[@]}")" "$SRC_SIDE" "$STAT" || die "Cannot reach the server"
    read_list S_SIZE S_TIME "$listing"
    for path in "${FROM[@]}"; do
        [[ ${S_SIZE[$path]-} =~ ^[0-9]+$ ]] || die "Not a file: $path"
    done
}

# Server paths must be absolute and outside the staff area; sftp cannot quote ' or \.
check_paths() {
    local p remote
    if [ "$MODE" = push ]; then remote=("${TO[@]}"); else remote=("${FROM[@]}"); fi
    for p in "${FROM[@]}" "${TO[@]}"; do
        case $p in *\'* | *\\* | *$'\n'* | *$'\t'* | -*) die "Unsupported path (use / and no quotes): $p" ;; esac
    done
    for p in "${remote[@]}"; do
        if [ -n "$FORBIDDEN" ]; then
            case $p/ in "$FORBIDDEN"/*) die "$FORBIDDEN is staff-maintained; never use it" ;; esac
        fi
        case $p in
            /*) ;;
            *) die "Server paths must be absolute: $p" ;;
        esac
    done
}

# copy_all: copy FROM to TO in rounds until every copy has the source's size and time (sftp -p sets it).
copy_all() {
    local round i from to size tsize listing renamed verb conflicts=()
    local cmds=() asides=()
    local -A dirs=()
    [[ $PORT =~ ^[0-9]+$ ]] || die "Set PORT to the instance's current SSH port; it changes whenever the instance restarts"
    [ -n "$SERVER" ] || die "Set SERVER=user@host in server.env (copy server.env.example) or the environment"
    check_paths
    if [ "$MODE" = push ]; then verb=put; else verb=get; fi
    for ((round = 1; ; round++)); do
        capture listing "$(printf '%s\n' "${TO[@]}")" "$DST_SIDE" "$STAT" || die "Cannot reach the server"
        read_list T_SIZE T_TIME "$listing"
        cmds=()
        asides=()
        conflicts=()
        dirs=()
        for i in "${!FROM[@]}"; do
            from=${FROM[i]} to=${TO[i]}
            size=${S_SIZE[$from]} tsize=${T_SIZE[$to]-}
            if [ -z "$tsize" ]; then
                cmds+=("$verb -p '$from' '$to'")
            elif [ "$tsize" = "$size" ] && [ "${T_TIME[$to]}" = "${S_TIME[$from]}" ]; then
                continue
            # A shorter copy written since the source last changed is an interrupted one: resume it.
            elif [[ $tsize =~ ^[0-9]+$ ]] && [ "$tsize" -lt "$size" ] && [ "${T_TIME[$to]}" -ge "${S_TIME[$from]}" ]; then
                cmds+=("re$verb -p '$from' '$to'")
            elif [ "$REPLACE" = 1 ] && [ "$tsize" != dir ]; then
                asides+=("$to")
                cmds+=("$verb -p '$from' '$to'")
            else
                conflicts+=("$to")
                continue
            fi
            if [ "$MODE" = push ]; then
                to=${to%/*}
                while [ -n "$to" ]; do
                    dirs["$to"]=1
                    to=${to%/*}
                done
            else
                case $to in */*) mkdir -p -- "${to%/*}" ;; esac
            fi
        done
        [ ${#cmds[@]} -gt 0 ] || break
        [ "$round" -le "$ROUNDS" ] || die "Still incomplete after $ROUNDS rounds; partial copies kept, run the same command again"
        if [ "$round" -gt 1 ]; then
            log "Round $round in $(((round - 1) * 30))s: ${#cmds[@]} file(s) still to copy"
            sleep $(((round - 1) * 30))
        fi
        if [ ${#asides[@]} -gt 0 ]; then
            capture renamed "$(printf '%s\n' "${asides[@]}")" "$DST_SIDE" "$ASIDE" "$STAMP" || die "Cannot reach the server"
            echo "$renamed"
            if [[ $renamed == *FAILED* ]]; then die "Could not rename the files above"; fi
        fi
        log "Copying ${#cmds[@]} file(s) with sftp (round $round)"
        {
            if [ ${#dirs[@]} -gt 0 ]; then printf -- "-mkdir '%s'\n" "${!dirs[@]}" | LC_ALL=C sort; fi
            printf '%s\n' "${cmds[@]}"
        } | sftp -S "$SSH" -P "$PORT" "$SERVER" || log "sftp stopped with an error; checking what arrived"
    done
    if [ ${#conflicts[@]} -gt 0 ]; then
        log "NOT COPIED: a different file is already at these paths (rerun with --replace to rename them aside):"
        printf '  %s\n' "${conflicts[@]}"
        log "Copied and checked: $((${#FROM[@]} - ${#conflicts[@]})) of ${#FROM[@]} files"
        return 1
    fi
    log "OK: all ${#FROM[@]} file(s) at the target match the source (size and modification time)"
}

main() {
    local usage
    usage=$(sed -n '2,11s/^# \{0,1\}//p' "$0")
    [ $# -ge 3 ] && [ $# -le 4 ] || { echo "$usage"; exit 2; }
    case $1 in push | pull) set_mode "$1" ;; *) echo "$usage"; exit 2 ;; esac
    case ${4:-} in '') ;; --replace) REPLACE=1 ;; *) echo "$usage"; exit 2 ;; esac
    [[ $PORT =~ ^[0-9]+$ ]] || die "Set PORT to the instance's current SSH port; it changes whenever the instance restarts"
    [ -n "$SERVER" ] || die "Set SERVER=user@host in server.env (copy server.env.example) or the environment"
    FROM=("$2")
    TO=("$3")
    check_paths # before the server is asked to list anything
    FROM=()
    TO=()
    expand "$2" "$3"
    log "$MODE ${#FROM[@]} file(s): $2 -> $3"
    copy_all
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0 # sourced by bootstrap.sh: functions only
main "$@"
