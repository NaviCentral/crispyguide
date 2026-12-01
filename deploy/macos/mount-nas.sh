#!/bin/bash
# Mount the NAS share at ~/nas if it isn't mounted, or has gone stale.
#
# Run by cron at boot and every five minutes (setup-nas.sh installs that), and
# safe to run by hand. The share's address, with the account's name and
# password, is the single line of ~/.crispyguide-nas, which setup-nas.sh writes
# readable by its owner only. Nothing here prints it.
#
# After a wrong password it stops trying, so a changed password can't lock the
# NAS account out by retrying every five minutes: run setup-nas.sh again.

MOUNT="${CG_NAS_DIR:-$HOME/nas}"
SECRET="$HOME/.crispyguide-nas"
REFUSED="$HOME/.crispyguide-nas.refused"

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

mounted() { /sbin/mount | grep -q " on ${MOUNT} (smbfs"; }

# A listing that hangs or errors means the server went away under the mount. One
# that is "not permitted" doesn't: that is macOS privacy protection refusing this
# process (cron has no access to network volumes unless granted Full Disk Access),
# and the mount is fine for everything that is allowed to use it.
answers() {
    local out
    out=$(/usr/bin/perl -e 'alarm 15; exec @ARGV' /bin/ls "$MOUNT" 2>&1 >/dev/null) && return 0
    case "$out" in *"not permitted"*) return 0 ;; esac
    return 1
}

if mounted; then
    answers && exit 0
    say "the mount at $MOUNT isn't answering; remounting"
    /sbin/umount -f "$MOUNT" 2>/dev/null
fi
if [ ! -r "$SECRET" ]; then
    say "no $SECRET: run deploy/macos/setup-nas.sh once"
    exit 1
fi
if [ -e "$REFUSED" ]; then
    exit 1  # said once already, when it was refused
fi
mkdir -p "$MOUNT"
if [ -n "$(/bin/ls -A "$MOUNT" 2>/dev/null)" ]; then
    say "$MOUNT has files in it and isn't the share; not mounting over them"
    exit 1
fi

# soft: fail rather than hang when the NAS is off. nobrowse: keep it out of Finder.
error=$(/sbin/mount_smbfs -o soft,nobrowse "$(cat "$SECRET")" "$MOUNT" 2>&1)
if mounted; then
    say "mounted the NAS share at $MOUNT"
    exit 0
fi
case "$error" in
    *uthentication*)
        touch "$REFUSED"
        say "the NAS refused the saved name or password; not retrying until setup-nas.sh is run again"
        ;;
    *)
        # The address holds the password, so the error is reported without it.
        say "couldn't mount the NAS share: $(echo "$error" | sed -e 's#//[^ ]*@#//...@#g' | tail -1)"
        ;;
esac
exit 1
