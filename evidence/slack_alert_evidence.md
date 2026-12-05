# Alertmanager-to-Slack Delivery Evidence (Redacted)

**Roll Number:** `22I-1271`  
**Timestamp (UTC):** `2026-12-05T06:29:32Z`  
**Alertmanager Container:** `nvda-alertmanager` (`prom/alertmanager:v0.27.0`, port `9093`)  
**Alert Rule:** `NvdaDriftDetected` (defined in `monitoring/alert_rules.yml`, `expr: nvda_drift_detected == 1`)

---

## 1. Secret Hygiene & Runtime Config Injection
- Real Slack webhook URL was supplied exclusively via untracked `.env` (`SLACK_WEBHOOK_URL=https://hooks.slack.com/services/<REDACTED_T>/<REDACTED_B>/<REDACTED_TOKEN>`).
- `monitoring/alertmanager-entrypoint.sh` rendered `/etc/alertmanager/alertmanager.yml.tmpl` into ephemeral `/tmp/alertmanager.yml` at container start; zero webhook credentials exist in Git history or Docker image layers.

## 2. Alert Dispatched via Alertmanager API (`POST /api/v2/alerts`)
```json
{
  "fingerprint": "0a49258887b1d994",
  "labels": {
    "alertname": "NvdaDriftDetected",
    "roll_no": "22I-1271",
    "service": "nvda-market-intelligence",
    "severity": "warning"
  },
  "annotations": {
    "summary": "NVDA statistical drift detected (verification test)",
    "description": "Alertmanager-to-Slack verification alert for nvda-22I-1271 (nvda_drift_detected=1)."
  },
  "receivers": [
    { "name": "slack-alerts" }
  ],
  "startsAt": "2026-12-05T06:29:32.000Z",
  "endsAt": "2026-12-05T06:34:32.000Z",
  "status": {
    "state": "active",
    "inhibitedBy": [],
    "silencedBy": []
  }
}
```

## 3. Verified Alertmanager Delivery Metrics (`GET http://localhost:9093/metrics`)
Observed 9 seconds after submission (after `group_wait: 5s` elapsed):

```prometheus
alertmanager_notifications_total{integration="slack"} 1
alertmanager_notifications_failed_total{integration="slack",reason="clientError"} 0
alertmanager_notifications_failed_total{integration="slack",reason="contextCanceled"} 0
alertmanager_notifications_failed_total{integration="slack",reason="contextDeadlineExceeded"} 0
alertmanager_notifications_failed_total{integration="slack",reason="other"} 0
alertmanager_notifications_failed_total{integration="slack",reason="serverError"} 0
```

## 4. Verification Summary
- **Prometheus Scrape Target:** `nvda-api` (`http://api:8000/metrics`) confirmed `health: "up"`.
- **Grafana Provisioned Dashboard:** `NVDA Market Intelligence — Operational Dashboard (22I-1271)` confirmed live via `GET http://localhost:3000/api/dashboards/uid/nvda-ops-22i-1271`.
- **Alertmanager -> Slack Delivery:** Confirmed `1` successful Slack notification and `0` delivery errors across all failure categories.
