/**
 * Guaranteed 15/30-Minute Always-On Cloud Monitor in Google Apps Script (script.google.com).
 *
 * Why: GitHub Actions `schedule` crons run on best-effort shared queues and can lag or skip
 * for hours during load. Google Apps Script time-driven triggers run dependably on Google's
 * servers 24/7 even when your Windows laptop is completely shut down.
 *
 * Setup (2 minutes):
 *   1. Open https://script.google.com -> New Project.
 *   2. Paste this entire file into Code.gs and save.
 *   3. Project Settings -> Script Properties -> Add:
 *        HEARTBEAT_GIST_ID      = <your gist id>
 *        HEARTBEAT_GH_TOKEN     = <your github token with gist scope>
 *        REPORT_TO_EMAIL        = i.rishisharma2007@gmail.com
 *        GITHUB_DISPATCH_TOKEN  = <optional repo PAT with actions:write to dispatch rich PNG workflow>
 *   4. Run `installCloudTrigger()` once and authorize permissions.
 *   5. Optionally select `testCloudEmailNow` and click Run once to verify delivery immediately.
 */

var GIST_FILENAME = "webnet_telemetry.json";
var GITHUB_REPO = "Rishisharma029/live-internet-neural-net";
var GITHUB_WORKFLOW = "cloud_progress_monitor.yml";
var DEDUP_MINUTES = 24;
var STALE_MINUTES = 15;

function installCloudTrigger() {
  var triggers = ScriptApp.getProjectTriggers();
  for (var i = 0; i < triggers.length; i++) {
    if (triggers[i].getHandlerFunction() === "checkWebNetAndEmail") {
      ScriptApp.deleteTrigger(triggers[i]);
    }
  }
  ScriptApp.newTrigger("checkWebNetAndEmail").timeBased().everyMinutes(15).create();
}

function _fetchGistState(gistId, ghToken) {
  var url = "https://api.github.com/gists/" + gistId;
  var resp = UrlFetchApp.fetch(url, {
    method: "get",
    headers: {
      Authorization: "Bearer " + ghToken,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    }
  });
  var gist = JSON.parse(resp.getContentText());
  var rawContent = (gist.files && gist.files[GIST_FILENAME] && gist.files[GIST_FILENAME].content) || "{}";
  return JSON.parse(rawContent);
}

function _patchGistState(gistId, ghToken, stateDoc) {
  var url = "https://api.github.com/gists/" + gistId;
  var patchPayload = { files: {} };
  patchPayload.files[GIST_FILENAME] = { content: JSON.stringify(stateDoc, null, 2) };
  UrlFetchApp.fetch(url, {
    method: "patch",
    contentType: "application/json",
    headers: {
      Authorization: "Bearer " + ghToken,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    },
    payload: JSON.stringify(patchPayload)
  });
}

function _tryDispatchGitHubWorkflow(dispatchToken, forceSend) {
  if (!dispatchToken) return false;
  try {
    var apiUrl = "https://api.github.com/repos/" + GITHUB_REPO + "/actions/workflows/" + GITHUB_WORKFLOW + "/dispatches";
    var resp = UrlFetchApp.fetch(apiUrl, {
      method: "post",
      contentType: "application/json",
      muteHttpExceptions: true,
      headers: {
        Authorization: "Bearer " + dispatchToken,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
      },
      payload: JSON.stringify({
        ref: "main",
        inputs: { force_send: forceSend ? "true" : "false" }
      })
    });
    return resp.getResponseCode() >= 200 && resp.getResponseCode() < 300;
  } catch (err) {
    return false;
  }
}

function _esc(val) {
  return String(val === undefined || val === null ? "" : val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _clampPct(v) {
  var n = Number(v || 0);
  if (isNaN(n)) return 0;
  return Math.max(0, Math.min(100, n));
}

function _barRow(label, pct, detail, color) {
  var safePct = _clampPct(pct).toFixed(1);
  return (
    "<tr>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;font-weight:600;width:32%;'>" + _esc(label) + "</td>" +
    "<td style='padding:7px 10px;border:1px solid #cbd5e1;'>" +
    "<div style='background:#e2e8f0;border-radius:999px;height:11px;width:100%;overflow:hidden;'>" +
    "<div style='background:" + color + ";height:11px;width:" + safePct + "%;border-radius:999px;'></div></div>" +
    "<div style='margin-top:4px;font-size:11.5px;color:#475569;'><strong>" + safePct + "%</strong> &mdash; " + _esc(detail) + "</div>" +
    "</td></tr>"
  );
}

function testCloudEmailNow() {
  checkWebNetAndEmail(true);
}

function checkWebNetAndEmail(forceSend) {
  var isForced = forceSend === true;
  var props = PropertiesService.getScriptProperties();
  var gistId = props.getProperty("HEARTBEAT_GIST_ID");
  var ghToken = props.getProperty("HEARTBEAT_GH_TOKEN");
  var dispatchToken = props.getProperty("GITHUB_DISPATCH_TOKEN") || "";
  var toEmail = props.getProperty("REPORT_TO_EMAIL") || Session.getActiveUser().getEmail();
  if (!gistId || !ghToken) {
    throw new Error("Missing HEARTBEAT_GIST_ID or HEARTBEAT_GH_TOKEN in Script Properties.");
  }

  var stateDoc = _fetchGistState(gistId, ghToken);
  var nowSec = Date.now() / 1000.0;
  var lastEmailSec = Number(stateDoc.last_email_utc || 0);
  if (!isForced && lastEmailSec > 0 && (nowSec - lastEmailSec) / 60.0 < DEDUP_MINUTES) {
    return;
  }

  // First try triggering GitHub Actions workflow_dispatch on demand for full PNG charts.
  if (_tryDispatchGitHubWorkflow(dispatchToken, isForced)) {
    Utilities.sleep(30000);
    var refreshed = _fetchGistState(gistId, ghToken);
    var updatedEmailSec = Number(refreshed.last_email_utc || 0);
    if (updatedEmailSec > lastEmailSec) {
      return; // GitHub Actions delivered the full PNG-chart report cleanly.
    }
    stateDoc = refreshed;
  }

  var lastHbSec = Number(stateDoc.last_heartbeat_utc || 0);
  var hbAgeMin = lastHbSec > 0 ? Math.round((nowSec - lastHbSec) / 60.0) : 9999;
  var snap = stateDoc.snapshot || {};
  var st = snap.state || {};
  var ar = snap.archive || {};
  var bm = (snap.benchmark || st.fixed_benchmark || {}).latest || {};
  var domains = bm.domains || [];

  var step = st.step !== undefined ? st.step : "Unknown";
  var initLoss = Number(st.initial_loss || 4.585) || 4.585;
  var emaLoss = Number(st.ema_loss || initLoss);
  var valLoss = Number(st.val_loss || initLoss);
  var benchLoss = Number(bm.bench_loss || initLoss);
  var tokensSeen = Number(st.tokens_seen || 0);
  var milestone = 100000000;
  while (tokensSeen >= milestone) milestone += 100000000;

  var tokenPct = _clampPct((tokensSeen / milestone) * 100.0);
  var lossCutPct = _clampPct(((initLoss - emaLoss) / initLoss) * 100.0);
  var valCutPct = _clampPct(((initLoss - valLoss) / initLoss) * 100.0);
  var emaAccPct = _clampPct(st.ema_acc || 0);
  var benchAccPct = _clampPct(bm.bench_acc || 0);
  var masteryPct = ((lossCutPct + valCutPct + emaAccPct + benchAccPct) / 4.0).toFixed(1);

  var isOffline = !snap.online || hbAgeMin >= STALE_MINUTES;
  var subject = isOffline
    ? "WebNet v2 Offline Alert - Laptop Closed (Last Step " + step + ")"
    : "WebNet v2 Cloud Progress Report - Step " + step;

  var plainBody =
    "WebNet v2 Google Cloud Monitor (" + new Date().toUTCString() + ")\n" +
    "Status: " + (isOffline ? "OFFLINE (Laptop closed / shut down)" : "ONLINE") + "\n" +
    "Last Heartbeat: " + (stateDoc.last_heartbeat_iso || "Unknown") + " (" + hbAgeMin + " min ago)\n" +
    "Step: " + step + " | Tokens Seen: " + tokensSeen.toLocaleString() + "\n" +
    "Overall Mastery: " + masteryPct + "% | EMA Loss: " + emaLoss.toFixed(4) + " | Bench Acc: " + benchAccPct.toFixed(1) + "%\n" +
    "Archive Docs: " + Number(ar.total_docs || 0).toLocaleString() + "\n";

  var domainRows = "";
  for (var d = 0; d < domains.length; d++) {
    var dom = domains[d];
    domainRows +=
      "<tr>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;font-weight:600;'>" + _esc(dom.domain) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + Number(dom.loss || 0).toFixed(4) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + Number(dom.bpb || 0).toFixed(3) + "</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + Number(dom.acc || 0).toFixed(1) + "%</td>" +
      "<td style='padding:6px 8px;border:1px solid #cbd5e1;text-align:right;'>" + Number(dom.delta_vs_best || 0).toFixed(4) + "</td>" +
      "</tr>";
  }

  var headerBg = isOffline ? "#7f1d1d" : "#0f172a";
  var htmlBody =
    "<!DOCTYPE html><html><body style='margin:0;padding:0;background:#f4f6f9;font-family:Segoe UI,Arial,sans-serif;color:#1e293b;'>" +
    "<div style='max-width:740px;margin:20px auto;background:#fff;border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;'>" +
    "<div style='background:" + headerBg + ";color:#fff;padding:20px 24px;'>" +
    "<div style='font-size:11px;text-transform:uppercase;letter-spacing:1px;color:#cbd5e1;'>WebNet v2 Google Cloud Monitor</div>" +
    "<h1 style='margin:4px 0 0 0;font-size:20px;'>" + (isOffline ? "Laptop Shut Down / Offline" : "Cloud Progress Report") + " &mdash; Step " + _esc(step) + "</h1>" +
    "<p style='margin:6px 0 0 0;font-size:13px;color:#e2e8f0;'>Last Heartbeat: " + _esc(stateDoc.last_heartbeat_iso || "Unknown") + " (" + hbAgeMin + " min ago)</p>" +
    "</div><div style='padding:20px 24px;'>" +
    (isOffline
      ? "<div style='background:#fef2f2;border:1px solid #fca5a5;border-radius:6px;padding:12px 14px;margin-bottom:16px;font-size:13px;color:#7f1d1d;'>" +
        "<strong>Guaranteed Cloud Failover:</strong> Your Windows laptop has been unreachable for <strong>" + hbAgeMin + " minutes</strong>. " +
        "Showing the last checkpoint telemetry before shutdown.</div>"
      : "") +
    "<table style='width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:16px;'><tbody>" +
    _barRow("Overall Neural Mastery", masteryPct, "Composite of Entropy Cut & Accuracy", "#0f172a") +
    _barRow("Token Milestone", tokenPct, (tokensSeen / 1e6).toFixed(2) + "M / " + (milestone / 1e6).toFixed(0) + "M tokens", "#2563eb") +
    _barRow("Train Entropy Reduction", lossCutPct, "Loss " + initLoss.toFixed(3) + " -> " + emaLoss.toFixed(4), "#7c3aed") +
    _barRow("Locked 16-Doc Bench Acc", benchAccPct, "Bench Loss " + benchLoss.toFixed(4), "#059669") +
    "</tbody></table>" +
    (domainRows
      ? "<table style='width:100%;border-collapse:collapse;font-size:12px;'><thead><tr style='background:#1e293b;color:#fff;'>" +
        "<th style='padding:7px 8px;text-align:left;'>Domain</th><th style='padding:7px 8px;text-align:right;'>Loss</th>" +
        "<th style='padding:7px 8px;text-align:right;'>BPB</th><th style='padding:7px 8px;text-align:right;'>Acc</th>" +
        "<th style='padding:7px 8px;text-align:right;'>Delta Best</th></tr></thead><tbody>" + domainRows + "</tbody></table>"
      : "") +
    "<p style='margin:16px 0 0 0;font-size:12px;color:#64748b;'>Sent automatically by Google Apps Script cloud monitor (runs 24/7 even when laptop is powered off).</p>" +
    "</div></div></body></html>";

  MailApp.sendEmail({
    to: toEmail,
    subject: subject,
    body: plainBody,
    htmlBody: htmlBody
  });

  stateDoc.last_email_utc = nowSec;
  stateDoc.last_email_source = "google-apps-script";
  _patchGistState(gistId, ghToken, stateDoc);
}
