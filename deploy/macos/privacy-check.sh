#!/bin/bash
# Shows why macOS is refusing the background services access to the NAS share.
#
# macOS records each privacy decision (which program asked, and why it was
# refused) in the system log, which only an admin account can read. This makes
# the scheduler try the share again, reads the log from that moment on as an
# admin, and saves the relevant lines to /tmp/crispyguide-privacy.txt.
#
# Run it yourself from a terminal:
#
#     ssh -t haruhi 'bash crispyguide/deploy/macos/privacy-check.sh'
#
# It asks for an admin account's name. macOS then asks for that account's
# password itself; this script never sees or stores it. Nothing is changed: it
# only reads, and the saved lines hold program names and paths, no secrets.

set -u
OUT=/tmp/crispyguide-privacy.txt
# The admin account writes the log here, so it has to be writable by it. It holds
# log lines only and is removed at the end.
RAW=$(mktemp /tmp/crispyguide-privacy-raw.XXXXXX)
chmod 666 "$RAW"
trap 'rm -f "$RAW"' EXIT
# Privacy decisions (tccd) and the kernel's refusals that follow from them.
FILTER='subsystem == "com.apple.TCC" OR sender == "Sandbox"'

printf "An admin account on this Mac [stebe]: "
read -r admin
admin="${admin:-stebe}"
if ! id "$admin" >/dev/null 2>&1; then
    echo "There is no account called $admin here."
    exit 1
fi

# Read from just before the attempt, however long the password takes to type.
start=$(date '+%Y-%m-%d %H:%M:%S')
echo "Restarting the scheduler so it tries the share again (8 seconds)..."
sudo -n /bin/launchctl kickstart -k system/com.crispyguide.scheduler
sleep 8

echo
echo "Reading the privacy log as $admin. Type $admin's password at the prompt"
echo "(nothing shows as you type), then press Enter."
su "$admin" -c "/usr/bin/log show --start '$start' --info --debug --style compact --predicate '$FILTER' > '$RAW' 2>&1"
echo

{
    echo "# scheduler said:"
    grep "NAS storage" "$HOME"/crispyguide/logs/scheduler*.log | tail -n 1
    echo "# log lines about Python, this project or the share, since $start ($(wc -l < "$RAW" | tr -d ' ') lines read):"
    grep -i -E "python|crispyguide|NetworkVolumes|SystemPolicyAllFiles|/nas" "$RAW" \
        | cut -c1-1800 | tail -n 120
    echo "# anything the log command itself complained about:"
    grep -i -E "^log:|^su:|sorry|incorrect|Could not open" "$RAW" | head -n 5
} > "$OUT"
chmod 600 "$OUT"

found=$(grep -c -i -E "python|crispyguide" "$OUT")
echo "Saved $(wc -l < "$OUT" | tr -d ' ') lines to $OUT ($found mention Python or this project)."
echo "Nothing was changed. Tell Claude it has run."
