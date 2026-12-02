/**
 * Optional Guaranteed 30-Minute Backup Monitor in Google Apps Script (script.google.com).
 *
 * Why: GitHub Actions `schedule` crons run on best-effort shared queues and can occasionally
 * lag or skip runs during peak load. Google Apps Script time-driven triggers run directly on
 * Google's cloud every 30 minutes even when your laptop is completely shut down.
 *
 * Setup (2 minutes):
 *   1. Open https://script.google.com -> New Project.
 *   2. Paste this file into Code.gs.
 *   3. Project Settings -> Script Properties -> Add:
 *        HEARTBEAT_GIST_ID  = <your gist id>
 *        HEARTBEAT_GH_TOKEN = <your github token with gist scope>
 *        REPORT_TO_EMAIL    = i.rishisharma2007@gmail.com
 *   4. Run `install30MinTrigger()` once and authorize Gmail permissions.
 */

var GIST_FILENAME = "webnet_telemetry.json";
var DEDUP_MINUTES = 24;
var STALE_MINUTES = 15;

function install30MinTrigger() {
  var triggers = ScriptApp.getProjectTriggers();
  for (var i = 0; i < triggers.length; i++) {
    if (triggers[i].getHandlerFunction() === "checkWebNetAndEmail") {
      ScriptApp.deleteTrigger(triggers[i]);
    }
  }
  ScriptApp.newTrigger("checkWebNetAndEmail").timeBased().everyMinutes(30).create();
}

function checkWebNetAndEmail() {
  var props = PropertiesService.getScriptProperties();
  var gistId = props.getProperty("HEARTBEAT_GIST_ID");
  var ghToken = props.getProperty("HEARTBEAT_GH_TOKEN");
  var toEmail = props.getProperty("REPORT_TO_EMAIL") || Session.getActiveUser().getEmail();
  if (!gistId || !ghToken) {
    throw new Error("Missing HEARTBEAT_GIST_ID or HEARTBEAT_GH_TOKEN in Script Properties.");
  }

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
  var stateDoc = JSON.parse(rawContent);

  var nowSec = Date.now() / 1000.0;
  var lastEmailSec = Number(stateDoc.last_email_utc || 0);
  if (lastEmailSec > 0 && (nowSec - lastEmailSec) / 60.0 < DEDUP_MINUTES) {
    return;
  }

  var lastHbSec = Number(stateDoc.last_heartbeat_utc || 0);
  var hbAgeMin = lastHbSec > 0 ? Math.round((nowSec - lastHbSec) / 60.0) : 9999;
  var snap = stateDoc.snapshot || {};
  var st = snap.state || {};
  var ar = snap.archive || {};
  var step = st.step !== undefined ? st.step : "Unknown";
  var isOffline = !snap.online || hbAgeMin >= STALE_MINUTES;

  var subject = isOffline
    ? "WebNet v2 Offline Alert - Laptop Closed (Last Step " + step + ")"
    : "WebNet v2 Cloud Progress Report - Step " + step;

  var body =
    "WebNet v2 Google Cloud Monitor (" + new Date().toUTCString() + ")\n" +
    "Status: " + (isOffline ? "OFFLINE (Laptop closed / shut down)" : "ONLINE") + "\n" +
    "Last Heartbeat: " + (stateDoc.last_heartbeat_iso || "Unknown") + " (" + hbAgeMin + " min ago)\n" +
    "Step: " + step + " | Tokens Seen: " + (st.tokens_seen || "N/A") + "\n" +
    "EMA Loss: " + (st.ema_loss || "N/A") + " | EMA Acc: " + (st.ema_acc || "N/A") + "%\n" +
    "Val Loss: " + (st.val_loss || "N/A") + " | Archive Docs: " + (ar.total_docs || "N/A") + "\n";

  MailApp.sendEmail(toEmail, subject, body);

  stateDoc.last_email_utc = nowSec;
  stateDoc.last_email_source = "google-apps-script";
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
