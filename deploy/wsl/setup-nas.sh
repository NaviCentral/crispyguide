#!/bin/bash
# One-time setup of the NAS share on a WSL worker (friday): asks for the NAS
# account, mounts the share at ~/nas for the worker's user, and adds it to
# /etc/fstab so it is mounted whenever WSL starts.
#
# Run it yourself, as root inside WSL, from a terminal:
#
#     ssh -t friday "wsl -d Ubuntu-24.04 -u root -e bash /home/stebe/crispyguide/deploy/wsl/setup-nas.sh"
#
# It installs Ubuntu's cifs-utils package if it's missing. The password is asked
# for at a hidden prompt and saved in /etc/crispyguide-nas.cred, readable by root
# only. It is never printed or logged.
#
# Run it again to change the password, or with --remove to undo everything.

set -u
HOST="${NAS_HOST:-navi.home.arpa}"
SHARE="${NAS_SHARE:-quant}"
OWNER="${NAS_OWNER:-stebe}"
MOUNT="/home/$OWNER/nas"
CRED="/etc/crispyguide-nas.cred"

if [ "$(id -u)" != 0 ]; then
    echo "Run this as root inside WSL: wsl -u root -e bash $0"
    exit 1
fi
if ! id "$OWNER" >/dev/null 2>&1; then
    echo "There is no user $OWNER here; set NAS_OWNER to the worker's user."
    exit 1
fi

without_our_line() { grep -v "[[:space:]]$MOUNT[[:space:]]\+cifs[[:space:]]" /etc/fstab 2>/dev/null; }

write_fstab() {  # the lines given on stdin become /etc/fstab
    local new
    new=$(mktemp)
    cat > "$new"
    cat "$new" > /etc/fstab
    rm -f "$new"
    systemctl daemon-reload 2>/dev/null
}

if [ "${1:-}" = "--remove" ]; then
    umount "$MOUNT" 2>/dev/null
    without_our_line | write_fstab
    rm -f "$CRED"
    echo "Removed: the fstab entry, the saved credentials, and the mount at $MOUNT."
    exit 0
fi

if ! command -v mount.cifs >/dev/null 2>&1; then
    echo "Installing cifs-utils from Ubuntu's repository..."
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cifs-utils
    if ! command -v mount.cifs >/dev/null 2>&1; then
        echo "Couldn't install cifs-utils; nothing changed."
        exit 1
    fi
fi

echo "Setting up //$HOST/$SHARE at $MOUNT for $OWNER"
printf "NAS account name [quant]: "
read -r user
user="${user:-quant}"
printf "Password for %s on the NAS (not shown): " "$user"
read -r -s password
echo
if [ -z "$password" ]; then
    echo "No password entered; nothing changed."
    exit 1
fi

umask 077
printf 'username=%s\npassword=%s\n' "$user" "$password" > "$CRED"
unset password
chmod 600 "$CRED"

mkdir -p "$MOUNT"
chown "$OWNER": "$MOUNT"
# Files belong to the worker's user and to nobody else. soft: fail rather than
# hang when the NAS is off. noauto with x-systemd.automount: mounted on first use
# rather than while WSL is still starting, when its own `mount -a` runs before the
# network is up, fails, and prints a warning on every start.
options="credentials=$CRED,uid=$(id -u "$OWNER"),gid=$(id -g "$OWNER"),file_mode=0600,dir_mode=0700,soft,nofail,_netdev,noauto,x-systemd.automount"
{
    without_our_line
    echo "//$HOST/$SHARE $MOUNT cifs $options 0 0"
} | write_fstab

umount "$MOUNT" 2>/dev/null  # so a new password is actually tried
if ! mount "$MOUNT"; then
    without_our_line | write_fstab
    rm -f "$CRED"
    echo "It didn't mount (see the line above), so nothing was saved. Check the name and"
    echo "password, and that this account may use the share, then run this again."
    exit 1
fi

probe="$MOUNT/.crispyguide-write-test.$$"
if runuser -u "$OWNER" -- touch "$probe" 2>/dev/null; then
    rm -f "$probe"
    echo "Mounted, and $OWNER can write to it."
else
    echo "Mounted, but $OWNER can't write to it: give the NAS account write access to"
    echo "the share. Everything else is in place."
fi
df -h "$MOUNT" | tail -1 | awk '{print "Free space: " $4 " of " $2}'
echo "It will be mounted again whenever WSL starts."
