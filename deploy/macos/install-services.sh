#!/bin/bash
# Install crispyguide's background services on macOS. Run once, as an admin:
#
#     sudo bash /Users/quant/crispyguide/deploy/macos/install-services.sh [user]
#
# [user] is the account the code is deployed to (default: quant). Run
# scripts/deploy.py haruhi first so the code and its .venv exist.
#
# This installs four LaunchDaemons that start at boot without anyone logged in,
# run as [user], and restart if they crash:
#
#   com.crispyguide.web        web UI           port 8501
#   com.crispyguide.lake       lake file server port 8502
#   com.crispyguide.jupyter    JupyterLab       port 8888
#   com.crispyguide.scheduler  06:30 local: update, broker sync, scheduled questions
#
# It also adds /etc/sudoers.d/crispyguide, which lets [user] restart exactly
# these four services (and nothing else) so deploys can pick up new code.
#
# Re-running it is safe; it replaces the existing services.

set -euo pipefail

user="${1:-quant}"
labels=(web lake jupyter scheduler)

if [[ $EUID -ne 0 ]]; then
    echo "run this with sudo" >&2
    exit 1
fi
if ! id "$user" >/dev/null 2>&1; then
    echo "no such user: $user" >&2
    exit 1
fi

home="$(dscl . -read "/Users/$user" NFSHomeDirectory | awk '{print $2}')"
repo="$home/crispyguide"
cg="$repo/.venv/bin/cg"

if [[ ! -x "$cg" ]]; then
    echo "$cg not found: deploy the code first (python scripts/deploy.py haruhi)" >&2
    exit 1
fi
if ! grep -Eq "^JUPYTER_TOKEN=.+" "$repo/.env" 2>/dev/null; then
    echo "$repo/.env must set JUPYTER_TOKEN (copy .env.example and fill it in)" >&2
    exit 1
fi
if ! grep -Eq "^SHARADAR_API_KEY=.+" "$repo/.env"; then
    echo "note: SHARADAR_API_KEY is not set yet; the daily update will fail until it is" >&2
fi

install -d -o "$user" -g staff -m 755 "$repo/logs"

args_for() {
    case "$1" in
        web)       echo "web --host 0.0.0.0 --port 8501" ;;
        lake)      echo "serve-lake --host 0.0.0.0 --port 8502" ;;
        jupyter)   echo "jupyter --host 0.0.0.0 --port 8888" ;;
        scheduler) echo "schedule --at 06:30" ;;
    esac
}

sudoers_cmds=()
for name in "${labels[@]}"; do
    label="com.crispyguide.$name"
    plist="/Library/LaunchDaemons/$label.plist"

    arg_xml="        <string>$cg</string>"
    for a in $(args_for "$name"); do
        arg_xml+=$'\n'"        <string>$a</string>"
    done

    launchctl bootout "system/$label" 2>/dev/null || true
    cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$label</string>
    <key>UserName</key>
    <string>$user</string>
    <key>GroupName</key>
    <string>staff</string>
    <key>WorkingDirectory</key>
    <string>$repo</string>
    <key>ProgramArguments</key>
    <array>
$arg_xml
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HOME</key>
        <string>$home</string>
        <key>USER</key>
        <string>$user</string>
        <key>PATH</key>
        <string>$repo/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>LANG</key>
        <string>en_US.UTF-8</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>30</integer>
    <key>StandardOutPath</key>
    <string>$repo/logs/$name.log</string>
    <key>StandardErrorPath</key>
    <string>$repo/logs/$name.log</string>
</dict>
</plist>
EOF
    chown root:wheel "$plist"
    chmod 644 "$plist"
    plutil -lint -s "$plist"
    sudoers_cmds+=("/bin/launchctl kickstart -k system/$label")
done

sudoers_tmp="$(mktemp)"
{
    echo "# Managed by crispyguide/deploy/macos/install-services.sh"
    echo "# Lets the deploy user restart the crispyguide services, nothing else."
    printf '%s ALL=(root) NOPASSWD: ' "$user"
    (IFS=,; echo "${sudoers_cmds[*]}" | sed 's/,/, /g')
} > "$sudoers_tmp"
visudo -cqf "$sudoers_tmp"
install -o root -g wheel -m 440 "$sudoers_tmp" /etc/sudoers.d/crispyguide
rm -f "$sudoers_tmp"

for name in "${labels[@]}"; do
    launchctl bootstrap system "/Library/LaunchDaemons/com.crispyguide.$name.plist"
done

echo "installed and started: ${labels[*]}"
echo "logs: $repo/logs/"
