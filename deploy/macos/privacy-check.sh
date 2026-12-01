#!/bin/bash
# Shows why macOS is refusing the background services access to the NAS share.
#
# macOS records each privacy decision (which program asked, and why it was
# refused) in the system log, which only an admin account can read. This makes
# the scheduler try the share again, reads the last minute of that log as an
# admin, and saves the relevant lines to /tmp/crispyguide-privacy.txt.
#
# Run it yourself from a terminal:
#
#     ssh -t haruhi 'bash crispyguide/deploy/macos/privacy-check.sh'
#
# It asks for an admin account's name. macOS then asks for that account's
# password itself, at a hidden prompt; this script never sees or stores it.
# Nothing is changed: it only reads, and the saved lines hold program names and
# paths, no secrets.

set -u
OUT=/tmp/crispyguide-privacy.txt
RAW=$(mktemp /tmp/crispyguide-privacy-raw.XXXXXX)
trap 'rm -f "$RAW"' EXIT
FILTER='subsystem == "com.apple.TCC"'
SHOW="/usr/bin/log show --last 50s --info --debug --style compact --predicate '$FILTER'"

printf "An admin account on this Mac [stebe]: "
read -r admin
admin="${admin:-stebe}"
if ! id "$admin" >/dev/null 2>&1; then
    echo "There is no account called $admin here."
    exit 1
fi

echo "Restarting the scheduler so it tries the share again..."
sudo -n /bin/launchctl kickstart -k system/com.crispyguide.scheduler
sleep 8

# Only the log command's output goes to the file: the password prompts must stay
# on the screen. (Capturing su's own output hid its prompt, so it seemed to hang.)
echo
echo "Reading the privacy log as $admin."
echo ">>> Type $admin's password now (nothing shows as you type), then press Enter."
su "$admin" -c "$SHOW 2>&1" > "$RAW"
if grep -q "Could not open local log store" "$RAW"; then
    echo
    echo "Reading it needs sudo as well."
    echo ">>> Type $admin's password again when asked: once for su, once for sudo."
    su "$admin" -c "sudo $SHOW 2>&1" > "$RAW"
fi
echo

{
    echo "# scheduler said:"
    grep "NAS storage" "$HOME"/crispyguide/logs/scheduler*.log | tail -n 1
    echo "# privacy log lines about Python, this project or the share ($(wc -l < "$RAW" | tr -d ' ') lines read):"
    grep -i -E "python|crispyguide|NetworkVolumes|SystemPolicyAllFiles|kTCCServiceSystemPolicy" "$RAW" \
        | cut -c1-1600 | tail -n 80
    echo "# anything the log command itself complained about:"
    grep -i -E "^log:|^su:|sorry|incorrect|not permitted" "$RAW" | head -n 5
} > "$OUT"
chmod 600 "$OUT"

found=$(grep -c -i -E "python|crispyguide" "$OUT")
echo "Saved $(wc -l < "$OUT" | tr -d ' ') lines to $OUT ($found mention Python or this project)."
echo "Nothing was changed. Tell Claude it has run."
