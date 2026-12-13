#!/usr/bin/env bash
# Compress and encrypt the files of an SGLang --log-requests-target folder, then delete the plaintext.
# Runs on the server; dsctl.sh start launches it beside every SGLang server:
#   bash log-archive.sh [--server-pid PID] DIR ARCHIVE_DIR
#   bash log-archive.sh --self-test   (gpg, zstd and the key work on a probe file, then it is removed)
# While PID lives, it archives every INTERVAL seconds the files SGLang has rotated away
# (<host>_<rank>.log.<time>). Once PID has exited, or without --server-pid, it archives every file
# left in DIR, the last <host>_<rank>.log too, and exits. A file some process still has open is skipped.
# Each file becomes ARCHIVE_DIR/<DIR name>_<file name>.zst.gpg: zstd, tested, then encrypted to the
# public key LOG_ARCHIVE_KEY (a fingerprint; imported from LOG_ARCHIVE_PUBKEY into
# LOG_ARCHIVE_GNUPGHOME, which holds no secret key), written under a temporary name, flushed to disk
# and renamed into place. Only then is the plaintext deleted; a failed step keeps it for the next pass.
# Decrypt on the PC: gpg -d FILE.zst.gpg | zstd -d --long=31 > FILE.jsonl
# Deletes only regular files under LOG_ARCHIVE_ROOT (default /root), never under /inspire, the
# network tenant drive.
set -euo pipefail
pid=''
if [ "${1:-}" = --server-pid ]; then
    pid=${2:?--server-pid needs a PID}
    shift 2
fi
[ $# = 2 ] && [ "$1" != --self-test ] || [ "$*" = --self-test ] || { sed -n '2,15s/^# \{0,1\}//p' "$0" >&2; exit 2; }
: "${LOG_ARCHIVE_KEY:?Set LOG_ARCHIVE_KEY, the fingerprint of the key to encrypt to}"
: "${LOG_ARCHIVE_PUBKEY:?Set LOG_ARCHIVE_PUBKEY, the file holding that public key}"
: "${LOG_ARCHIVE_GNUPGHOME:?Set LOG_ARCHIVE_GNUPGHOME, a keyring folder for the public key only}"
ROOT=${LOG_ARCHIVE_ROOT:-/root}
ZSTD=${ZSTD:-$(command -v zstd || echo /opt/conda/bin/zstd)}
INTERVAL=${INTERVAL:-60}
# --long=31 finds the screenshots that recur across a file; above that the level hardly matters
# (13 December 2026: 10.9x at any level from 3 to 22 on 945 MB). Peak memory about 2 GiB.
ZSTD_ARGS=(-12 --long=31 -T4)

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
# The resolved path of $1, if it is under ROOT and not on /inspire; dies otherwise.
inside() {
    local p
    p=$(realpath -e -- "$1") || die "$1 does not exist"
    case $p/ in /inspire/*) die "refusing $p: it is on the network tenant drive" ;; esac
    case $p/ in "$ROOT"/*) echo "$p" ;; *) die "refusing $p: it is outside $ROOT" ;; esac
}
# True while PID runs; a zombie counts as gone (a stopped server can stay <defunct>).
alive() {
    local s
    s=$(ps -o stat= -p "$1" 2> /dev/null) || return 1
    s=${s//[[:space:]]/}
    [ -n "$s" ] && [ "${s:0:1}" != Z ]
}
encrypt() {
    gpg --homedir "$LOG_ARCHIVE_GNUPGHOME" --batch --yes --quiet --trust-model always --compress-algo none \
        --recipient "$LOG_ARCHIVE_KEY!" "$@"
}

if [ "$1" != --self-test ]; then
    mkdir -p "$1" "$2"
    dir=$(inside "$1")
    archive=$(inside "$2")
fi
[ -x "$ZSTD" ] || command -v "$ZSTD" > /dev/null || die "zstd not found; install it with server-packages.sh"
command -v gpg > /dev/null || die "gpg not found; install it with server-packages.sh"
mkdir -p -m 700 "$LOG_ARCHIVE_GNUPGHOME"
gpg --homedir "$LOG_ARCHIVE_GNUPGHOME" --batch --quiet --import "$LOG_ARCHIVE_PUBKEY" ||
    die "cannot import $LOG_ARCHIVE_PUBKEY"
# A sign-only fingerprint imports fine but cannot encrypt: find out now, not on every file.
echo test | encrypt --encrypt > /dev/null ||
    die "cannot encrypt to $LOG_ARCHIVE_KEY; it must name the encryption subkey in $LOG_ARCHIVE_PUBKEY"
if [ "$1" = --self-test ]; then
    probe=$(mktemp -d)
    echo probe > "$probe/probe.log"
    if ! "$ZSTD" -q "${ZSTD_ARGS[@]}" -o "$probe/probe.zst" -- "$probe/probe.log" ||
        ! encrypt --output "$probe/probe.gpg" --encrypt "$probe/probe.zst" || [ ! -s "$probe/probe.gpg" ]; then
        rm -rf -- "$probe"
        die "self-test: could not compress and encrypt a probe file"
    fi
    rm -rf -- "$probe"
    log "Self-test passed: zstd, gpg and key $LOG_ARCHIVE_KEY can archive a file"
    exit 0
fi

# Archive one closed file; returns non-zero and keeps the plaintext when any step fails.
archive_one() {
    local f=$1 out tmp enc
    if command -v fuser > /dev/null && fuser -s -- "$f" 2> /dev/null; then
        log "skipping ${f##*/}: still open"
        return 1
    fi
    out=$archive/${dir##*/}_${f##*/}.zst.gpg
    # A previous pass archived it but stopped before deleting the plaintext.
    if [ -s "$out" ]; then rm -f -- "$f"; return 0; fi
    tmp=$archive/.${out##*/}.$$.zst
    enc=$archive/.${out##*/}.$$.part
    if nice -n 19 "$ZSTD" -q -f "${ZSTD_ARGS[@]}" -o "$tmp" -- "$f" &&
        "$ZSTD" -q -t --long=31 -- "$tmp" &&
        encrypt --output "$enc" --encrypt "$tmp" &&
        sync -- "$enc" &&
        mv -f -- "$enc" "$out"; then
        rm -f -- "$tmp" "$f"
        log "archived ${f##*/}: $(du -h -- "$out" | cut -f1) as ${out##*/}"
    else
        rm -f -- "$tmp" "$enc"
        log "ERROR: could not archive ${f##*/}; plaintext kept for the next pass" >&2
        return 1
    fi
}

# Archive the rotated files, or with "all" every file in DIR.
pass() {
    local f
    for f in "$dir"/*.log.* ${1:+"$dir"/*.log}; do
        [ -f "$f" ] && [ ! -L "$f" ] && f=$(inside "$f") || continue
        archive_one "$f" || true
    done
}

log "Archiving $dir into $archive${pid:+ while server PID $pid runs} (zstd ${ZSTD_ARGS[*]}, key $LOG_ARCHIVE_KEY)"
if [ -n "$pid" ]; then
    while alive "$pid"; do
        pass
        sleep "$INTERVAL"
    done
fi
pass all
rmdir -- "$dir" 2> /dev/null || log "Left in $dir: $(ls -A "$dir" | tr '\n' ' ')"
log "Done"
