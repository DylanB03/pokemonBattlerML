#!/usr/bin/env node
/**
 * Automated, zero-manual-recording Pokémon Showdown replay video capturer.
 *
 * Uses Playwright + cached Chromium 148 + CDP `Page.startScreencast` +
 * Remotion's bundled full H.264 FFmpeg (concat demuxer with exact per-frame
 * wall-clock durations) to produce a crisp, zero-drift, sped-up 60fps
 * 1280x720 MP4 (<= 15s) + frame-accurate `sync_manifest.json`.
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const args = {
    replay: "",
    telemetry: path.join(__dirname, "public/data/telemetry.json"),
    outDir: path.join(__dirname, "public/media"),
    syncOut: path.join(__dirname, "public/data/sync_manifest.json"),
    playerName: "PBPolicy",
    playerLabel: "",
    opponentLabel: "",
    targetBattleSeconds: 14.5,
    chromePath:
      "/home/dylan/.cache/ms-playwright/chromium-1223/chrome-linux64/chrome",
  };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    const v = argv[i + 1];
    if (k === "--replay") {
      args.replay = v;
      i++;
    } else if (k === "--telemetry") {
      args.telemetry = v;
      i++;
    } else if (k === "--out-dir") {
      args.outDir = v;
      i++;
    } else if (k === "--sync-out") {
      args.syncOut = v;
      i++;
    } else if (k === "--player-name") {
      args.playerName = v;
      i++;
    } else if (k === "--player-label") {
      args.playerLabel = v;
      i++;
    } else if (k === "--opponent-label") {
      args.opponentLabel = v;
      i++;
    } else if (k === "--target-battle-seconds") {
      args.targetBattleSeconds = Number(v);
      i++;
    } else if (k === "--chrome-path") {
      args.chromePath = v;
      i++;
    }
  }
  if (!args.replay) {
    throw new Error("Missing required --replay <path-to-.html>");
  }
  return args;
}

function findFfmpeg() {
  const candidates = [
    path.join(
      __dirname,
      "node_modules/@remotion/compositor-linux-x64-gnu/ffmpeg"
    ),
    path.join(
      __dirname,
      "node_modules/@remotion/compositor-linux-x64-musl/ffmpeg"
    ),
    "/usr/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error(
    `Could not find full FFmpeg binary. Checked: ${candidates.join(", ")}`
  );
}

function extractBattleLog(html) {
  const match = html.match(
    /<script[^>]*class="battle-log-data"[^>]*>([\s\S]*?)<\/script>/i
  );
  if (!match) {
    throw new Error(
      "Could not find <script class='battle-log-data'> in replay HTML"
    );
  }
  return match[1];
}

function detectPlayerSide(battleLog, playerName) {
  const escaped = playerName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const reP1 = new RegExp(`^\\|player\\|p1\\|${escaped}\\|`, "mi");
  const reP2 = new RegExp(`^\\|player\\|p2\\|${escaped}\\|`, "mi");
  if (reP2.test(battleLog)) return "p2";
  if (reP1.test(battleLog)) return "p1";
  return "p1";
}

function sanitizeBattleLog(battleLog, playerSide, playerLabel, opponentLabel) {
  if (!playerLabel && !opponentLabel) return battleLog;
  const oppSide = playerSide === "p1" ? "p2" : "p1";
  const pMatch = battleLog.match(new RegExp(`^\\|player\\|${playerSide}\\|([^|\\n]+)\\|`, "m"));
  const oMatch = battleLog.match(new RegExp(`^\\|player\\|${oppSide}\\|([^|\\n]+)\\|`, "m"));
  const origPlayer = pMatch ? pMatch[1] : "";
  const origOpp = oMatch ? oMatch[1] : "";
  const nextPlayer = playerLabel || origPlayer;
  const nextOpp = opponentLabel || origOpp;

  return battleLog
    .split("\n")
    .filter((line) => !line.startsWith("|c|") && !line.startsWith("|c:|") && !line.startsWith("|raw|"))
    .map((line) => {
      if (line.startsWith(`|player|${playerSide}|`) && origPlayer) {
        return line.replace(`|player|${playerSide}|${origPlayer}|`, `|player|${playerSide}|${nextPlayer}|`);
      }
      if (line.startsWith(`|player|${oppSide}|`) && origOpp) {
        return line.replace(`|player|${oppSide}|${origOpp}|`, `|player|${oppSide}|${nextOpp}|`);
      }
      if (line.startsWith("|win|")) {
        const winner = line.slice(5).trim();
        if (origPlayer && winner.toLowerCase() === origPlayer.toLowerCase()) return `|win|${nextPlayer}`;
        if (origOpp && winner.toLowerCase() === origOpp.toLowerCase()) return `|win|${nextOpp}`;
      }
      if ((line.startsWith("|j|") || line.startsWith("|l|")) && (origPlayer || origOpp)) {
        let out = line;
        if (origPlayer) out = out.split(origPlayer).join(nextPlayer);
        if (origOpp) out = out.split(origOpp).join(nextOpp);
        return out;
      }
      return line;
    })
    .join("\n");
}

function buildCleanReplayHtml(battleLog) {
  const escapedLog = battleLog.replace(/<\/script>/gi, "<\\/script>");
  return `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<base href="https://play.pokemonshowdown.com/" />
<title>Showdown Clean Stage Capture</title>
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 1280px;
    height: 720px;
    overflow: hidden;
    background: #070b14;
  }
  .wrapper.replay-wrapper {
    max-width: none !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 1280px !important;
    height: 720px !important;
    position: relative !important;
    background: #070b14 !important;
  }
  /* Scale native 640x360 Showdown battle stage cleanly to 1280x720 */
  .battle {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    margin: 0 !important;
    border: none !important;
    transform: scale(2) !important;
    transform-origin: top left !important;
    z-index: 10 !important;
  }
  /* Keep battle-log & controls in DOM for MutationObserver & clicking, visually offscreen */
  .battle-log, .replay-controls, .replay-controls-2, .foehint, h1, p, .header, .pfx-topbar {
    opacity: 0 !important;
    position: fixed !important;
    left: -9999px !important;
    top: 0 !important;
    pointer-events: auto !important;
  }
</style>
</head>
<body>
<div class="wrapper replay-wrapper">
  <div class="battle"></div>
  <div class="battle-log"></div>
  <div class="replay-controls"></div>
  <div class="replay-controls-2"></div>
  <script type="text/plain" class="battle-log-data">${escapedLog}</script>
</div>
<script src="https://play.pokemonshowdown.com/js/replay-embed.js"></script>
</body>
</html>`;
}

function startLocalServer(html) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(html);
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

function alignStepsToEvents(steps, events, totalRawMs, speedFactor) {
  const turnStartMs = new Map();
  const switchEventsByTurn = new Map();
  let currentTurn = 0;

  for (const ev of events) {
    if (ev.type === "turn") {
      currentTurn = ev.turn;
      if (!turnStartMs.has(ev.turn)) {
        turnStartMs.set(ev.turn, ev.ms);
      }
    } else if (ev.type === "player_switch") {
      const list = switchEventsByTurn.get(currentTurn) || [];
      list.push(ev.ms);
      switchEventsByTurn.set(currentTurn, list);
    }
  }

  const rawTimes = [];
  const forcedCursorByTurn = new Map();

  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    const t = st.showdown_turn;
    let tMs = turnStartMs.get(t);
    if (st.forced_switch) {
      const swList = switchEventsByTurn.get(t) || [];
      const cIdx = forcedCursorByTurn.get(t) || 0;
      if (cIdx < swList.length) {
        tMs = Math.max(0, swList[cIdx] - 350);
        forcedCursorByTurn.set(t, cIdx + 1);
      } else if (tMs !== undefined) {
        tMs = tMs + 1200;
      }
    }
    if (tMs === undefined) {
      const frac = i / Math.max(1, steps.length);
      tMs = frac * totalRawMs;
    }
    rawTimes.push(Math.max(0, tMs));
  }

  const spedDurationMs = Math.round(totalRawMs / speedFactor);
  const aligned = [];
  let prevRel = -1;
  for (let i = 0; i < steps.length; i++) {
    let spedMs = Math.round(rawTimes[i] / speedFactor);
    if (spedMs <= prevRel) {
      spedMs = Math.min(spedDurationMs - 80, prevRel + 100);
    }
    prevRel = spedMs;
    aligned.push({
      step_index: steps[i].step_index,
      showdown_turn: steps[i].showdown_turn,
      forced_switch: steps[i].forced_switch,
      raw_ms: Math.round(rawTimes[i]),
      video_ms: spedMs,
    });
  }
  return { aligned, spedDurationMs };
}

async function main() {
  const args = parseArgs(process.argv);
  const ffmpegPath = findFfmpeg();
  const replayHtml = fs.readFileSync(args.replay, "utf-8");
  const telemetry = JSON.parse(fs.readFileSync(args.telemetry, "utf-8"));
  const rawBattleLog = extractBattleLog(replayHtml);
  const playerSide = detectPlayerSide(rawBattleLog, args.playerName);
  const battleLog = sanitizeBattleLog(
    rawBattleLog,
    playerSide,
    args.playerLabel,
    args.opponentLabel
  );
  const effectivePlayerName = args.playerLabel || args.playerName;
  const cleanHtml = buildCleanReplayHtml(battleLog);

  fs.mkdirSync(args.outDir, { recursive: true });
  fs.mkdirSync(path.dirname(args.syncOut), { recursive: true });

  const { server, url } = await startLocalServer(cleanHtml);
  const frameDir = path.join(args.outDir, "_frames");
  fs.rmSync(frameDir, { recursive: true, force: true });
  fs.mkdirSync(frameDir, { recursive: true });

  console.log(
    `[capture] Battle=${telemetry.battle_id} | playerSide=${playerSide} | ffmpeg=${ffmpegPath}`
  );

  let browser;
  const capturedFrames = [];
  let events = [];
  let rawDurationMs = 1000;

  try {
    browser = await chromium.launch({
      executablePath: args.chromePath,
      headless: true,
      args: [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--autoplay-policy=no-user-gesture-required",
      ],
    });

    const context = await browser.newContext({
      viewport: { width: 1280, height: 720 },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    await page.goto(url, { waitUntil: "networkidle", timeout: 45000 });
    await page.waitForSelector(".battle .innerbattle", { timeout: 30000 });
    await page.waitForTimeout(1500);

    // Flip perspective so PBPolicy is always on bottom-left player camera side
    if (playerSide === "p2") {
      const flipped = await page.evaluate(() => {
        const btn =
          document.querySelector('button[data-action="switchViewpoint"]') ||
          document.querySelector('button[name="switchSides"]') ||
          Array.from(document.querySelectorAll("button")).find((b) =>
            /switch sides/i.test(b.textContent || "")
          );
        if (btn) {
          btn.click();
          return true;
        }
        return false;
      });
      if (flipped) {
        await page.waitForTimeout(500);
        console.log("[capture] Flipped perspective so PBPolicy is bottom-left.");
      }
    }

    // Install MutationObserver on .battle-log AND fast poller on .battle .turn
    await page.evaluate((playerName) => {
      window.__pbEvents = [];
      window.__pbEnded = false;
      window.__pbClockOrigin = performance.now();
      window.__pbLastTurn = -1;

      const logEl = document.querySelector(".battle-log");

      const scanText = (text, now) => {
        const turnMatch = text.match(/Turn\s+(\d+)/i);
        if (turnMatch) {
          const t = Number(turnMatch[1]);
          if (t > window.__pbLastTurn) {
            window.__pbLastTurn = t;
            window.__pbEvents.push({ type: "turn", turn: t, ms: now });
          }
        }
        if (
          text.includes("Go!") ||
          text.includes(`${playerName} sent out`)
        ) {
          window.__pbEvents.push({ type: "player_switch", text, ms: now });
        }
        if (text.includes("won the battle!")) {
          window.__pbEvents.push({ type: "win", text, ms: now });
          window.__pbEnded = true;
        }
      };

      if (logEl) {
        const observer = new MutationObserver((mutations) => {
          const now = performance.now() - window.__pbClockOrigin;
          for (const m of mutations) {
            for (const node of m.addedNodes) {
              if (node instanceof HTMLElement) {
                scanText((node.textContent || "").trim(), now);
                node.querySelectorAll("h2, .battle-history").forEach((child) => {
                  scanText((child.textContent || "").trim(), now);
                });
              }
            }
          }
        });
        observer.observe(logEl, { childList: true, subtree: true });
      }

      // Reliable 40ms poller on .battle .turn & full .battle-log end text
      window.__pbPoller = setInterval(() => {
        const now = performance.now() - window.__pbClockOrigin;
        const turnEl = document.querySelector(".battle .turn");
        if (turnEl) {
          const m = (turnEl.textContent || "").match(/Turn\s+(\d+)/i);
          if (m) {
            const t = Number(m[1]);
            if (t > window.__pbLastTurn) {
              window.__pbLastTurn = t;
              window.__pbEvents.push({ type: "turn", turn: t, ms: now });
            }
          }
        }
        if (logEl && !window.__pbEnded) {
          const fullText = logEl.textContent || "";
          if (fullText.includes("won the battle!")) {
            window.__pbEvents.push({ type: "win", text: "won", ms: now });
            window.__pbEnded = true;
          }
        }
      }, 40);
    }, effectivePlayerName);

    // Start CDP screencast right before pressing Play
    const cdp = await context.newCDPSession(page);
    const playWallOrigin = Date.now();
    let frameIdx = 0;

    cdp.on("Page.screencastFrame", async (payload) => {
      const ms = Math.max(0, Date.now() - playWallOrigin);
      const fname = `f_${String(frameIdx++).padStart(6, "0")}.jpg`;
      fs.writeFileSync(
        path.join(frameDir, fname),
        Buffer.from(payload.data, "base64")
      );
      capturedFrames.push({ file: fname, ms });
      try {
        await cdp.send("Page.screencastFrameAck", {
          sessionId: payload.sessionId,
        });
      } catch {
        // Ignore ack error on shutdown
      }
    });

    await cdp.send("Page.startScreencast", {
      format: "jpeg",
      quality: 94,
      maxWidth: 1280,
      maxHeight: 720,
      everyNthFrame: 1,
    });

    // Reset observer clock to match playWallOrigin and click Play
    const playClicked = await page.evaluate(() => {
      window.__pbClockOrigin = performance.now();
      const btn =
        document.querySelector('button[data-action="play"]') ||
        document.querySelector('button[name="play"]') ||
        document.querySelector(".playbutton") ||
        Array.from(document.querySelectorAll("button")).find((b) =>
          /play/i.test(b.textContent || "")
        );
      if (btn) {
        btn.click();
        return true;
      }
      return false;
    });
    console.log(`[capture] Play clicked: ${playClicked}`);

    // Wait for battle completion (max 240s)
    const pollStart = Date.now();
    while (Date.now() - pollStart < 240000) {
      const done = await page.evaluate(() => Boolean(window.__pbEnded));
      if (done) {
        await page.waitForTimeout(1000);
        break;
      }
      await page.waitForTimeout(250);
    }
    await page.evaluate(() => {
      if (window.__pbPoller) clearInterval(window.__pbPoller);
    });

    rawDurationMs = Math.max(1000, Date.now() - playWallOrigin);
    await cdp.send("Page.stopScreencast");
    await page.waitForTimeout(200);
    events = await page.evaluate(() => window.__pbEvents || []);
    await context.close();
  } finally {
    if (browser) await browser.close();
    server.close();
  }

  if (capturedFrames.length < 5) {
    throw new Error(`Too few screencast frames captured: ${capturedFrames.length}`);
  }

  const targetMs = Math.round(args.targetBattleSeconds * 1000);
  const speedFactor = Math.max(1.0, rawDurationMs / targetMs);
  console.log(
    `[capture] Captured ${capturedFrames.length} frames over ${(rawDurationMs / 1000).toFixed(2)}s -> speed=${speedFactor.toFixed(2)}x (events=${events.length})`
  );

  // Resample screencast frames cleanly to 60fps sped-up timeline so exact target duration holds
  const targetFps = 60;
  const totalOutFrames = Math.max(60, Math.round((targetMs / 1000) * targetFps));
  const concatLines = [];
  let srcCursor = 0;
  const frameDur = (1 / targetFps).toFixed(6);
  for (let outIdx = 0; outIdx < totalOutFrames; outIdx++) {
    const wantedRawMs = (outIdx / targetFps) * 1000 * speedFactor;
    while (
      srcCursor + 1 < capturedFrames.length &&
      capturedFrames[srcCursor + 1].ms <= wantedRawMs
    ) {
      srcCursor++;
    }
    concatLines.push(`file '${capturedFrames[srcCursor].file}'`);
    concatLines.push(`duration ${frameDur}`);
  }
  concatLines.push(
    `file '${capturedFrames[Math.min(srcCursor, capturedFrames.length - 1)].file}'`
  );

  const concatPath = path.join(frameDir, "concat.txt");
  fs.writeFileSync(concatPath, concatLines.join("\n") + "\n");

  const outMp4 = path.join(args.outDir, "showdown_match.mp4");
  execFileSync(
    ffmpegPath,
    [
      "-y",
      "-f",
      "concat",
      "-safe",
      "0",
      "-i",
      concatPath,
      "-r",
      "60",
      "-vf",
      "scale=1280:720:flags=lanczos",
      "-c:v",
      "libx264",
      "-preset",
      "medium",
      "-crf",
      "17",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      "-an",
      outMp4,
    ],
    { stdio: "inherit" }
  );

  fs.rmSync(frameDir, { recursive: true, force: true });

  const { aligned, spedDurationMs } = alignStepsToEvents(
    telemetry.steps,
    events,
    rawDurationMs,
    speedFactor
  );

  const manifest = {
    schema: "showdown-sync-manifest-v1",
    battle_id: telemetry.battle_id,
    player_side: playerSide,
    video_file: "media/showdown_match.mp4",
    raw_battle_ms: Math.round(rawDurationMs),
    speed_factor: Number(speedFactor.toFixed(3)),
    sped_duration_ms: spedDurationMs,
    fps: 60,
    steps: aligned,
  };
  fs.writeFileSync(args.syncOut, JSON.stringify(manifest, null, 2) + "\n");
  console.log(
    `[capture] Saved ${outMp4} (${(fs.statSync(outMp4).size / 1024 / 1024).toFixed(2)} MB) and ${args.syncOut}`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
