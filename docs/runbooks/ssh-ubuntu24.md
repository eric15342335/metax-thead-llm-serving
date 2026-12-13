# Restore SSH on an Ubuntu 24.04 instance

This procedure applies to CFFF instances booted from an Ubuntu 24.04 image, such as
`sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu24.04-amd64`. Ubuntu 22.04 images on the
same platform accept SSH normally and need none of this.

## Why SSH fails there

The image's own OpenSSH does not serve SSH. The platform injects its own daemon, built for
Ubuntu 22.04: `/etc/inspire/deps/ssh_9.8p1_ubuntu22.04/bin/sshd` with the config
`/root/.ssh/etc/sshd_config`, listening on container port 2222. The system `/etc/ssh`
configuration is not used. The platform also sets `LD_LIBRARY_PATH` to the MACA library
directories for every process in the container.

On a 24.04 image, that daemon runs against the wrong libraries. Ubuntu 24.04 has glibc 2.39 and
OpenSSL 3.0.13 where 22.04 had glibc 2.35 and OpenSSL 3.0.2, its PAM and NSS modules are the
noble ones, and the MACA directories come first in the library search path.

Observed from the PC, the TCP connection, the `OpenSSH_9.8` banner, key exchange, and host-key
verification all succeed, and the server advertises `publickey`. As soon as the client sends its
public key, the instance closes the TCP connection with no `SSH2_MSG_USERAUTH_PK_OK` or
`SSH2_MSG_USERAUTH_FAILURE` reply. The per-connection child process is dying at authentication,
not rejecting the key. A wrong or missing key returns a clean `Permission denied (publickey)` in
about a second.

Retrying quickly trips OpenSSH 9.8's `PerSourcePenalties` rate limit, which answers
`Not allowed at this time`. Leave a pause between attempts.

Jupyter Lab (port 8088) and `mx-smi` are separate services and are unaffected. On a fresh 24.04
instance, open the Jupyter Lab terminal from the platform web UI and paste the script below.

The script builds a clean config for the image's own OpenSSH 9.6p1 at `/usr/sbin/sshd`, validates
it, replaces the platform's 22.04 listener on port 2222, and runs the new daemon with
`LD_LIBRARY_PATH` cleared so it links against the system libraries. `UsePAM no` keeps it off PAM
entirely, and authentication is public key only, from `/root/.ssh/authorized_keys`. Existing host
keys stay in place, so the instance keeps its host identity and the PC sees no host-key warning.

Afterwards, SSH in from the PC as usual and carry on with the bootstrap.

```bash
bash -euo pipefail -c '
mkdir -p /run/sshd && chmod 0755 /run/sshd

# Build a clean native OpenSSH 9.6p1 config on port 2222, preserving existing HostKeys
{
  echo "Port 2222"
  echo "ListenAddress 0.0.0.0"
  echo "PermitRootLogin prohibit-password"
  echo "PubkeyAuthentication yes"
  echo "PasswordAuthentication no"
  echo "UsePAM no"
  echo "AuthorizedKeysFile /root/.ssh/authorized_keys"
  echo "Subsystem sftp /usr/lib/openssh/sftp-server"
  grep -E "^[[:space:]]*HostKey[[:space:]]+" /root/.ssh/etc/sshd_config || true
} > /tmp/sshd_config_u24

# Ensure at least one HostKey is configured if sshd_config relied on defaults
if ! grep -q "^HostKey" /tmp/sshd_config_u24; then
  ssh-keygen -A >/dev/null 2>&1 || true
fi

# Validate config BEFORE touching the running sshd
env -u LD_LIBRARY_PATH /usr/sbin/sshd -t -f /tmp/sshd_config_u24

# Swap the Ubuntu 22.04 sshd listener for native Ubuntu 24.04 sshd
OLD_PID=$(pgrep -xo sshd || true)
[ -n "$OLD_PID" ] && kill "$OLD_PID" && sleep 1

env -u LD_LIBRARY_PATH /usr/sbin/sshd -f /tmp/sshd_config_u24 -E /tmp/ssh_u24.log
sleep 1

echo "=== VERIFY ==="
ps -ef | grep -E "[s]shd"
ss -tlnp | grep ":2222"
'
```

## Notes

- Paste the script as one block. It is a single `bash -c` command, so a partial paste leaves an
  unterminated quote at the prompt.
- The final two lines verify the change: `ps` should show `/usr/sbin/sshd` and `ss` should show a
  listener on `0.0.0.0:2222`. The daemon writes its log to `/tmp/ssh_u24.log`.
- If no `sshd` process is running, `set -e` stops the script at `[ -n "$OLD_PID" ] && ...` before
  the new daemon starts. The platform daemon is normally running, so this happens only if SSH died
  earlier. Drop that line and rerun the rest.
- The new daemon is a foreground-launched process, not a platform service. It does not survive an
  instance restart or rebuild, so run this again after either.
- If the image has no `/usr/sbin/sshd`, validation fails and nothing is touched. Install it with
  `apt-get install -y --no-upgrade openssh-server`. `lib/server-packages.sh` cannot help here
  because the bootstrap copies it over, and the bootstrap needs SSH.
