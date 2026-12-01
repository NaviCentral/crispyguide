#!/bin/bash
# One-time setup of the NAS share on the server: asks for the NAS account, mounts
# the share at ~/nas, and keeps it mounted across reboots.
#
# Run it yourself, as the account the services run as, from a terminal:
#
#     ssh -t haruhi 'bash crispyguide/deploy/macos/setup-nas.sh'
#
# No admin rights are needed. The password is asked for at a hidden prompt and
# saved, inside the share's address, in ~/.crispyguide-nas, readable by this
# account only (as .env is). It is never printed or logged. While the share is
# being mounted the address is briefly visible in the process list to other
# accounts on this machine.
#
# Run it again to change the password, or with --remove to undo everything.

set -u
HOST="${NAS_HOST:-navi.home.arpa}"
SHARE="${NAS_SHARE:-quant}"
MOUNT="${CG_NAS_DIR:-$HOME/nas}"
SECRET="$HOME/.crispyguide-nas"
REFUSED="$HOME/.crispyguide-nas.refused"
HERE="$(cd "$(dirname "$0")" && pwd)"
MOUNTER="$HERE/mount-nas.sh"
LOG="$HOME/crispyguide/logs/nas.log"

without_our_cron() { crontab -l 2>/dev/null | grep -v "mount-nas.sh"; }

if [ "${1:-}" = "--remove" ]; then
    without_our_cron | crontab -
    /sbin/umount "$MOUNT" 2>/dev/null
    rm -f "$SECRET" "$REFUSED"
    echo "Removed: the cron entries, the saved address, and the mount at $MOUNT."
    exit 0
fi

# Percent-encode so any character can be part of a name or password in the address.
urlencode() {
    local LC_ALL=C s="$1" out="" c i
    for ((i = 0; i < ${#s}; i++)); do
        c="${s:i:1}"
        case "$c" in
            [a-zA-Z0-9.~_-]) out+="$c" ;;
            *) out+=$(printf '%%%02X' "'$c") ;;
        esac
    done
    printf '%s' "$out"
}

echo "Setting up //$HOST/$SHARE at $MOUNT"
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
printf '//%s:%s@%s/%s\n' "$(urlencode "$user")" "$(urlencode "$password")" "$HOST" "$SHARE" > "$SECRET"
unset password
chmod 600 "$SECRET"
rm -f "$REFUSED"

/sbin/umount "$MOUNT" 2>/dev/null  # so a new password is actually tried
mkdir -p "$(dirname "$LOG")"
if ! bash "$MOUNTER"; then
    rm -f "$SECRET"
    echo "It didn't mount (see the line above), so nothing was saved. Check the name and"
    echo "password, and that this account may use the share, then run this again."
    exit 1
fi

probe="$MOUNT/.crispyguide-write-test.$$"
if touch "$probe" 2>/dev/null; then
    rm -f "$probe"
    echo "Mounted, and this account can write to it."
else
    echo "Mounted, but this account can't write to it: give the NAS account write access"
    echo "to the share. Everything else is in place."
fi
/bin/df -h "$MOUNT" | tail -1 | awk '{print "Free space: " $4 " of " $2}'

# Keep it mounted: at boot (after the network has had a moment), and every five minutes.
{
    without_our_cron
    echo "@reboot sleep 45; /bin/bash $MOUNTER >> $LOG 2>&1"
    echo "*/5 * * * * /bin/bash $MOUNTER >> $LOG 2>&1"
} | crontab -
echo "It will be remounted at boot and checked every five minutes (log: $LOG)."
