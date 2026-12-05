#!/bin/sh
set -eu

WEBHOOK="${SLACK_WEBHOOK_URL:-}"
if [ -z "$WEBHOOK" ]; then
  # Safe non-routable placeholder so Alertmanager boots cleanly in offline dev without Slack credentials
  WEBHOOK="http://127.0.0.1:9999/slack-webhook-unconfigured"
fi

ESCAPED_WEBHOOK=$(printf '%s\n' "$WEBHOOK" | sed 's/[&/\]/\\&/g')
sed "s|__SLACK_WEBHOOK_URL__|${ESCAPED_WEBHOOK}|g" /etc/alertmanager/alertmanager.yml.tmpl > /tmp/alertmanager.yml

exec /bin/alertmanager \
  --config.file=/tmp/alertmanager.yml \
  --storage.path=/alertmanager \
  --web.listen-address=:9093
