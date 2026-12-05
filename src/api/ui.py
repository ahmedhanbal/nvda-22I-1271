"""Minimal self-contained Web Control Panel (alternative to .env) on port 8000 / 8271."""
from __future__ import annotations

CONTROL_PANEL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NVDA Market Intelligence (22I-1271)</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #121a2f;
      --border: #233055;
      --text: #e6ecf8;
      --muted: #92a2c4;
      --accent: #4ade80;
      --accent2: #60a5fa;
      --danger: #f87171;
      --input-bg: #090e1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .container { max-width: 780px; margin: 0 auto; }
    h1 { margin: 0 0 4px 0; font-size: 1.35rem; }
    .sub { color: var(--muted); font-size: 0.88rem; margin-bottom: 18px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 16px;
    }
    .card h2 { margin: 0 0 12px 0; font-size: 1rem; color: var(--accent2); }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin: 10px 0 4px 0; }
    input {
      width: 100%;
      padding: 9px 11px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--input-bg);
      color: var(--text);
      font-size: 0.9rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    input[readonly] { opacity: 0.75; cursor: not-allowed; }
    input:focus { outline: none; border-color: var(--accent2); }
    .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .actions { display: flex; gap: 10px; margin-top: 16px; flex-wrap: wrap; }
    button {
      padding: 9px 15px;
      border-radius: 8px;
      border: none;
      font-weight: 600;
      font-size: 0.88rem;
      cursor: pointer;
    }
    .btn-primary { background: #22c55e; color: #052e16; }
    .btn-danger { background: #331922; color: var(--danger); border: 1px solid rgba(248,113,113,0.4); }
    .msg { margin-top: 12px; padding: 9px 12px; border-radius: 8px; font-size: 0.85rem; display: none; }
    .msg.show { display: block; }
    .msg.ok { background: rgba(74,222,128,0.12); border: 1px solid rgba(74,222,128,0.35); color: var(--accent); }
    .msg.err { background: rgba(248,113,113,0.12); border: 1px solid rgba(248,113,113,0.35); color: var(--danger); }
    .kv { display: grid; grid-template-columns: 150px 1fr; gap: 6px 10px; font-size: 0.86rem; }
    .k { color: var(--muted); }
    .v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-all; }
    .links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .links a {
      color: var(--accent2); text-decoration: none; font-size: 0.8rem;
      padding: 4px 9px; border-radius: 6px; border: 1px solid var(--border); background: var(--input-bg);
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>NVDA Market Intelligence — Replay Setup (22I-1271)</h1>
    <div class="sub">Runtime alternative to <code>.env</code>. Enter central replay credentials below to start unattended polling.</div>

    <div class="card">
      <h2>Replay Configuration</h2>
      <form id="replayForm">
        <label for="roll_no">ROLL_NO</label>
        <input id="roll_no" name="roll_no" value="22I-1271" readonly />

        <label for="market_api_url">MARKET_API_URL (base URL without /v1)</label>
        <input id="market_api_url" name="market_api_url" required placeholder="https://instructor-api.example.com" />

        <label for="market_api_token">MARKET_API_TOKEN</label>
        <input id="market_api_token" name="market_api_token" type="password" required placeholder="Bearer token" autocomplete="off" />

        <label for="session_id">SESSION_ID</label>
        <input id="session_id" name="session_id" required placeholder="Instructor session ID" />

        <div class="row-2">
          <div>
            <label for="poll_seconds">POLL_SECONDS</label>
            <input id="poll_seconds" name="poll_seconds" type="number" step="0.5" min="0.5" value="5" required />
          </div>
          <div>
            <label for="bars_limit">BARS_LIMIT (1–1500)</label>
            <input id="bars_limit" name="bars_limit" type="number" min="1" max="1500" value="750" required />
          </div>
        </div>

        <label for="slack_webhook_url">SLACK_WEBHOOK_URL (optional)</label>
        <input id="slack_webhook_url" name="slack_webhook_url" type="password" placeholder="https://hooks.slack.com/services/... (optional)" autocomplete="off" />

        <div class="actions">
          <button type="submit" class="btn-primary">Start Replay Agent</button>
          <button type="button" id="stopBtn" class="btn-danger">Stop Agent</button>
        </div>
      </form>
      <div id="formMsg" class="msg"></div>
    </div>

    <div class="card">
      <h2>Live Status</h2>
      <div class="kv">
        <div class="k">Mode</div><div class="v" id="stMode">--</div>
        <div class="k">Ready / Model</div><div class="v" id="stModel">--</div>
        <div class="k">Agent State</div><div class="v" id="stState">--</div>
        <div class="k">Last Event</div><div class="v" id="stEvent">--</div>
        <div class="k">Last Action</div><div class="v" id="stAction">--</div>
        <div class="k">Drift Detected</div><div class="v" id="stDrift">--</div>
        <div class="k">Last Receipt</div><div class="v" id="stReceipt">--</div>
        <div class="k">Slack Webhook</div><div class="v" id="stSlack">--</div>
      </div>
      <div class="links">
        <a href="/health" target="_blank">/health</a>
        <a href="/ready" target="_blank">/ready</a>
        <a href="/agent/status" target="_blank">/agent/status</a>
        <a href="/prediction/latest" target="_blank">/prediction/latest</a>
        <a href="/metrics" target="_blank">/metrics</a>
      </div>
    </div>
  </div>

  <script>
    let hydrated = false;
    function showMsg(text, ok) {
      const el = document.getElementById("formMsg");
      el.textContent = text;
      el.className = "msg show " + (ok ? "ok" : "err");
    }

    async function refresh() {
      try {
        const [rRes, sRes, cRes] = await Promise.all([
          fetch("/ready"), fetch("/agent/status"), fetch("/config/runtime")
        ]);
        const ready = await rRes.json();
        const st = await sRes.json();
        const cfg = await cRes.json();

        document.getElementById("stMode").textContent = (cfg.data_mode || "offline").toUpperCase();
        document.getElementById("stModel").textContent = (ready.ready ? "READY" : "NOT READY") + " (" + (ready.model_version || "none") + ")";
        document.getElementById("stState").textContent = st.state ?? "--";
        document.getElementById("stEvent").textContent = st.last_event_id ?? "none";
        document.getElementById("stAction").textContent = st.last_action ?? "none";
        document.getElementById("stDrift").textContent = st.drift_detected ? "TRUE" : "false";
        document.getElementById("stReceipt").textContent = st.last_receipt_id ?? "none";
        document.getElementById("stSlack").textContent = cfg.slack_configured ? "configured (hidden)" : "using .env / Alertmanager";

        if (!hydrated) {
          document.getElementById("roll_no").value = cfg.roll_no || "22I-1271";
          document.getElementById("market_api_url").value = cfg.market_api_url || "";
          document.getElementById("session_id").value = cfg.session_id || "";
          document.getElementById("poll_seconds").value = cfg.poll_seconds ?? 5;
          document.getElementById("bars_limit").value = cfg.bars_limit ?? 750;
          hydrated = true;
        }
      } catch (e) {}
    }

    document.getElementById("replayForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        roll_no: document.getElementById("roll_no").value.trim(),
        market_api_url: document.getElementById("market_api_url").value.trim(),
        market_api_token: document.getElementById("market_api_token").value.trim(),
        session_id: document.getElementById("session_id").value.trim(),
        poll_seconds: parseFloat(document.getElementById("poll_seconds").value),
        bars_limit: parseInt(document.getElementById("bars_limit").value, 10),
        slack_webhook_url: document.getElementById("slack_webhook_url").value.trim(),
      };
      try {
        const res = await fetch("/config/replay", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (res.ok) {
          document.getElementById("market_api_token").value = "";
          document.getElementById("slack_webhook_url").value = "";
          showMsg("Replay started for session " + data.session_id + ".", true);
          refresh();
        } else {
          showMsg("Rejected: " + JSON.stringify(data.detail || data), false);
        }
      } catch (err) {
        showMsg("Request failed: " + err, false);
      }
    });

    document.getElementById("stopBtn").addEventListener("click", async () => {
      const res = await fetch("/config/stop", { method: "POST" });
      const data = await res.json();
      showMsg("Agent stopped (" + data.state + ").", true);
      refresh();
    });

    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>
"""
