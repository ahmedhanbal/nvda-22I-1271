"""Lightweight self-contained HTML control panel for runtime replay configuration.

Served at GET / on port 8000 as an optional alternative to .env configuration.
Zero external CDN dependencies so it renders cleanly offline; never exposes
secrets and never allows modifying frozen drift/quality-gate policy constants.
"""
from __future__ import annotations

CONTROL_PANEL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NVDA Market Intelligence — Control Panel</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #121a2f;
      --border: #233055;
      --text: #e6ecf8;
      --muted: #92a2c4;
      --accent: #4ade80;
      --accent2: #60a5fa;
      --warn: #f59e0b;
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
      line-height: 1.5;
    }
    .container { max-width: 1020px; margin: 0 auto; }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 20px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.45rem; }
    .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 2px; }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: #17223e;
    }
    .badge.ok { color: var(--accent); border-color: rgba(74, 222, 128, 0.4); }
    .badge.warn { color: var(--warn); border-color: rgba(245, 158, 11, 0.4); }
    .badge.err { color: var(--danger); border-color: rgba(248, 113, 113, 0.4); }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }
    .card h2 {
      margin: 0 0 12px 0;
      font-size: 1.05rem;
      color: var(--accent2);
    }
    .kv-grid {
      display: grid;
      grid-template-columns: 140px 1fr;
      gap: 8px 10px;
      font-size: 0.88rem;
    }
    .kv-key { color: var(--muted); }
    .kv-val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-all; }
    label {
      display: block;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 4px;
      margin-top: 10px;
    }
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
    input:focus { outline: none; border-color: var(--accent2); }
    .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .actions {
      display: flex;
      gap: 10px;
      margin-top: 16px;
      flex-wrap: wrap;
    }
    button {
      padding: 10px 16px;
      border-radius: 8px;
      border: none;
      font-weight: 600;
      font-size: 0.88rem;
      cursor: pointer;
    }
    .btn-primary { background: #22c55e; color: #052e16; }
    .btn-primary:hover { background: #4ade80; }
    .btn-danger { background: #331922; color: var(--danger); border: 1px solid rgba(248, 113, 113, 0.4); }
    .btn-danger:hover { background: #47202d; }
    .msg {
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 0.85rem;
      display: none;
    }
    .msg.show { display: block; }
    .msg.ok { background: rgba(74, 222, 128, 0.12); border: 1px solid rgba(74, 222, 128, 0.35); color: var(--accent); }
    .msg.err { background: rgba(248, 113, 113, 0.12); border: 1px solid rgba(248, 113, 113, 0.35); color: var(--danger); }
    pre {
      background: var(--input-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow-x: auto;
      font-size: 0.8rem;
      margin: 0;
      color: #cbd5e1;
    }
    .links {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 8px;
    }
    .links a {
      color: var(--accent2);
      text-decoration: none;
      font-size: 0.82rem;
      padding: 5px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--input-bg);
    }
    .links a:hover { border-color: var(--accent2); }
    .note {
      font-size: 0.78rem;
      color: var(--muted);
      margin-top: 10px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>NVDA Market Intelligence — Control Panel</h1>
        <div class="subtitle">Runtime Replay Configuration (Alternative to <code>.env</code>) &amp; Live Operational Status</div>
      </div>
      <div>
        <span id="healthBadge" class="badge">Checking...</span>
        <span id="modeBadge" class="badge">Mode: --</span>
      </div>
    </header>

    <div class="grid">
      <div class="card">
        <h2>Replay Connection Settings</h2>
        <form id="replayForm">
          <div class="row-2">
            <div>
              <label for="roll_no">ROLL_NO</label>
              <input id="roll_no" name="roll_no" required placeholder="22I-1271" />
            </div>
            <div>
              <label for="session_id">SESSION_ID</label>
              <input id="session_id" name="session_id" required placeholder="replay-session-01" />
            </div>
          </div>

          <label for="market_api_url">MARKET_API_URL (base URL without /v1)</label>
          <input id="market_api_url" name="market_api_url" required placeholder="https://instructor-api.example.com" />

          <label for="market_api_token">MARKET_API_TOKEN (Bearer secret — never stored in logs)</label>
          <input id="market_api_token" name="market_api_token" type="password" required placeholder="Paste instructor bearer token" autocomplete="off" />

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

          <div class="actions">
            <button type="submit" class="btn-primary">Connect &amp; Start Replay Agent</button>
            <button type="button" id="stopBtn" class="btn-danger">Stop Replay Agent</button>
          </div>
        </form>
        <div id="formMsg" class="msg"></div>
        <div class="note">
          Frozen drift thresholds and model quality-gate criteria remain compiled in code and cannot be overridden here.
          Secrets are kept in process memory only and are never returned by any GET endpoint.
        </div>
      </div>

      <div class="card">
        <h2>Live Agent &amp; Service Status</h2>
        <div class="kv-grid">
          <div class="kv-key">Roll Number</div><div class="kv-val" id="stRoll">--</div>
          <div class="kv-key">Ready</div><div class="kv-val" id="stReady">--</div>
          <div class="kv-key">Active Model</div><div class="kv-val" id="stModel">--</div>
          <div class="kv-key">Agent State</div><div class="kv-val" id="stState">--</div>
          <div class="kv-key">Last Event ID</div><div class="kv-val" id="stEvent">--</div>
          <div class="kv-key">Last Action</div><div class="kv-val" id="stAction">--</div>
          <div class="kv-key">Drift Detected</div><div class="kv-val" id="stDrift">--</div>
          <div class="kv-key">Last Receipt ID</div><div class="kv-val" id="stReceipt">--</div>
          <div class="kv-key">Market API URL</div><div class="kv-val" id="stUrl">--</div>
          <div class="kv-key">Token Set</div><div class="kv-val" id="stToken">--</div>
        </div>
        <div class="links" style="margin-top:16px;">
          <a href="/health" target="_blank">/health</a>
          <a href="/ready" target="_blank">/ready</a>
          <a href="/agent/status" target="_blank">/agent/status</a>
          <a href="/prediction/latest" target="_blank">/prediction/latest</a>
          <a href="/metrics" target="_blank">/metrics</a>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Latest Prediction Envelope (<code>GET /prediction/latest</code>)</h2>
      <pre id="latestPred">No prediction attempted yet (HTTP 404).</pre>
    </div>
  </div>

  <script>
    let hydrated = false;

    function showMsg(text, ok) {
      const el = document.getElementById("formMsg");
      el.textContent = text;
      el.className = "msg show " + (ok ? "ok" : "err");
    }

    async function refreshStatus() {
      try {
        const [hRes, rRes, sRes, cRes] = await Promise.all([
          fetch("/health"),
          fetch("/ready"),
          fetch("/agent/status"),
          fetch("/config/runtime"),
        ]);
        const health = await hRes.json();
        const ready = await rRes.json();
        const status = await sRes.json();
        const cfg = await cRes.json();

        const hb = document.getElementById("healthBadge");
        hb.textContent = hRes.ok && rRes.ok ? "HEALTHY & READY" : "STARTING";
        hb.className = "badge " + (hRes.ok && rRes.ok ? "ok" : "warn");

        const mb = document.getElementById("modeBadge");
        mb.textContent = "Mode: " + (cfg.data_mode || "offline").toUpperCase();
        mb.className = "badge " + (cfg.data_mode === "replay" ? "ok" : "");

        document.getElementById("stRoll").textContent = status.roll_no ?? health.roll_no ?? "--";
        document.getElementById("stReady").textContent = String(ready.ready);
        document.getElementById("stModel").textContent = status.model_version ?? ready.model_version ?? "none";
        document.getElementById("stState").textContent = status.state ?? "--";
        document.getElementById("stEvent").textContent = status.last_event_id ?? "none";
        document.getElementById("stAction").textContent = status.last_action ?? "none";
        document.getElementById("stDrift").textContent = status.drift_detected ? "TRUE (ALERT)" : "false";
        document.getElementById("stReceipt").textContent = status.last_receipt_id ?? "none";
        document.getElementById("stUrl").textContent = cfg.market_api_url || "(not configured)";
        document.getElementById("stToken").textContent = cfg.token_configured ? "configured (hidden)" : "not set";

        if (!hydrated) {
          document.getElementById("roll_no").value = cfg.roll_no || "22I-1271";
          document.getElementById("session_id").value = cfg.session_id || "";
          document.getElementById("market_api_url").value = cfg.market_api_url || "";
          document.getElementById("poll_seconds").value = cfg.poll_seconds || 5;
          document.getElementById("bars_limit").value = cfg.bars_limit || 750;
          hydrated = true;
        }

        const pRes = await fetch("/prediction/latest");
        if (pRes.ok) {
          const pred = await pRes.json();
          document.getElementById("latestPred").textContent = JSON.stringify(pred, null, 2);
        } else {
          document.getElementById("latestPred").textContent = "No prediction attempted yet (HTTP 404).";
        }
      } catch (e) {
        const hb = document.getElementById("healthBadge");
        hb.textContent = "API UNREACHABLE";
        hb.className = "badge err";
      }
    }

    document.getElementById("replayForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        roll_no: document.getElementById("roll_no").value.trim(),
        session_id: document.getElementById("session_id").value.trim(),
        market_api_url: document.getElementById("market_api_url").value.trim(),
        market_api_token: document.getElementById("market_api_token").value.trim(),
        poll_seconds: parseFloat(document.getElementById("poll_seconds").value),
        bars_limit: parseInt(document.getElementById("bars_limit").value, 10),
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
          showMsg("Replay agent started for session " + data.session_id + " (" + data.market_api_url + ").", true);
          refreshStatus();
        } else {
          showMsg("Configuration rejected: " + JSON.stringify(data.detail || data), false);
        }
      } catch (err) {
        showMsg("Request failed: " + err, false);
      }
    });

    document.getElementById("stopBtn").addEventListener("click", async () => {
      try {
        const res = await fetch("/config/stop", { method: "POST" });
        const data = await res.json();
        showMsg("Replay agent stopped (state: " + data.state + ").", true);
        refreshStatus();
      } catch (err) {
        showMsg("Stop failed: " + err, false);
      }
    });

    refreshStatus();
    setInterval(refreshStatus, 3000);
  </script>
</body>
</html>
"""
