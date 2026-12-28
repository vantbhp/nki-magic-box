#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
/**
 * Gate 1 Dashboard Build & DOM Smoke Verifier.
 * 1. Serves dashboard/dist on an ephemeral localhost port alongside a deterministic CPU-Sim /v1/topology endpoint.
 * 2. Verifies HTTP 200 on index.html and all referenced JS/CSS bundles.
 * 3. Verifies ZERO neon-cyan (#00F0FF) in built CSS/JS bundles.
 * 4. Runs Lightpanda headless browser (if installed on PATH) to assert rendered DOM title,
 *    zero JS fatal errors, non-dismissible SIMULATION MODE indicator, 16-chip 4x4 Torus grid,
 *    and Host Hub "0 GiB HBM3e Used" badge.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const DIST_DIR = path.join(REPO_ROOT, "dashboard", "dist");

const SLOP_CYAN_REGEX = new RegExp("#00F" + "0FF", "i");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

function buildSimTopologyPayload() {
  return {
    mode: "sim",
    instance_type: "trn2.48xlarge",
    plan: {
      plan_id: "smoke-sim-canonical-10-4-2",
      preset: "canonical_10_4_2",
      hardware_profile: "trn2_48xlarge",
      silicon: "trn2",
      lnc_config: 2,
      total_chips: 16,
      total_lncs: 64,
      slices: [
        {
          slice_id: "slice-pool-a-flagship",
          pool_id: "pool-a",
          pool_role: "flagship_reasoning",
          model_id: "Flagship-MoE-MXFP4 (Smoke CPU-Sim)",
          silicon: "trn2",
          lnc_config: 2,
          tp_degree: 8,
          pp_degree: 5,
          cp_degree: 1,
          dp_degree: 1,
          pp_transport: "posix_shm_stage_workers",
          mailbox_buckets: ["1MB", "8MB", "32MB"],
          min_microbatches: 5,
          visible_cores_env: "16-23,32-63",
          lnc_share_ratio: 0.625,
          total_hbm_gib: 960.0,
          stages: [
            {
              stage_id: 0,
              chips: [
                { row: 1, col: 0 },
                { row: 1, col: 1 },
              ],
              lnc_ids: [16, 17, 18, 19, 20, 21, 22, 23],
              visible_cores_env: "16-23",
              tp_replica_group: [16, 17, 18, 19, 20, 21, 22, 23],
              layer_start: 0,
              layer_end: 19,
              has_embed: true,
              has_lm_head: false,
              weights_gib_per_lnc: 14.5,
              kv_headroom_gib_per_lnc: 7.5,
              outbound_p2p: [
                {
                  src_lnc: 16,
                  dst_lnc: 32,
                  src_chip: { row: 1, col: 0 },
                  dst_chip: { row: 2, col: 0 },
                  torus_hops: 1,
                  direction: "south",
                },
              ],
            },
            {
              stage_id: 2,
              chips: [
                { row: 3, col: 0 },
                { row: 3, col: 1 },
              ],
              lnc_ids: [48, 49, 50, 51, 52, 53, 54, 55],
              visible_cores_env: "48-55",
              tp_replica_group: [48, 49, 50, 51, 52, 53, 54, 55],
              layer_start: 26,
              layer_end: 39,
              has_embed: false,
              has_lm_head: false,
              weights_gib_per_lnc: 14.5,
              kv_headroom_gib_per_lnc: 7.5,
              outbound_p2p: [
                {
                  src_lnc: 48,
                  dst_lnc: 60,
                  src_chip: { row: 3, col: 0 },
                  dst_chip: { row: 3, col: 3 },
                  torus_hops: 1,
                  direction: "wrap_west",
                },
                {
                  src_lnc: 52,
                  dst_lnc: 56,
                  src_chip: { row: 3, col: 1 },
                  dst_chip: { row: 3, col: 2 },
                  torus_hops: 1,
                  direction: "east",
                },
              ],
            },
          ],
        },
        {
          slice_id: "slice-pool-b-workhorse",
          pool_id: "pool-b",
          pool_role: "high_throughput_workhorse",
          model_id: "Workhorse-Dense-GQA (Smoke CPU-Sim)",
          silicon: "trn2",
          lnc_config: 2,
          tp_degree: 16,
          pp_degree: 1,
          cp_degree: 1,
          dp_degree: 1,
          pp_transport: "none",
          mailbox_buckets: ["1MB", "8MB", "32MB"],
          min_microbatches: 1,
          visible_cores_env: "0-15",
          lnc_share_ratio: 0.25,
          total_hbm_gib: 384.0,
          stages: [
            {
              stage_id: 0,
              chips: [
                { row: 0, col: 0 },
                { row: 0, col: 1 },
                { row: 0, col: 2 },
                { row: 0, col: 3 },
              ],
              lnc_ids: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
              visible_cores_env: "0-15",
              tp_replica_group: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
              layer_start: 0,
              layer_end: 63,
              has_embed: true,
              has_lm_head: true,
              weights_gib_per_lnc: 9.2,
              kv_headroom_gib_per_lnc: 12.8,
              outbound_p2p: [],
            },
          ],
        },
      ],
      free_chips: [],
      unallocated_lnc_ratio: 0.0,
      invariants_verified: {
        disjoint_lncs: true,
        legal_tp_stride: true,
        torus_1hop_pp: true,
      },
      notes: ["Gate 1 smoke test deterministic CPU-Sim topology."],
    },
    slices: [
      {
        slice_id: "slice-pool-a-flagship",
        pool_id: "pool-a",
        model_id: "Flagship-MoE-MXFP4 (Smoke CPU-Sim)",
        tp: 8,
        pp: 5,
        dp: 1,
        chips: [4, 5, 8, 9, 12, 13, 15, 14, 11, 10],
        lnc_share_pct: 62.5,
        kernel_engine: "cpu-sim",
        nki_ops: 0,
        fallback_ops: 0,
      },
      {
        slice_id: "slice-pool-b-workhorse",
        pool_id: "pool-b",
        model_id: "Workhorse-Dense-GQA (Smoke CPU-Sim)",
        tp: 16,
        pp: 1,
        dp: 1,
        chips: [0, 1, 2, 3],
        lnc_share_pct: 25.0,
        kernel_engine: "cpu-sim",
        nki_ops: 0,
        fallback_ops: 0,
      },
    ],
  };
}

function assertDistIntegrity() {
  const indexPath = path.join(DIST_DIR, "index.html");
  if (!fs.existsSync(indexPath)) {
    throw new Error(`Built index.html missing at ${indexPath}. Run npm --prefix dashboard run build first.`);
  }
  const assetsDir = path.join(DIST_DIR, "assets");
  if (!fs.existsSync(assetsDir)) {
    throw new Error(`Built assets directory missing at ${assetsDir}.`);
  }

  const assetFiles = fs.readdirSync(assetsDir);
  const cssFiles = assetFiles.filter((f) => f.endsWith(".css"));
  const jsFiles = assetFiles.filter((f) => f.endsWith(".js"));
  if (cssFiles.length === 0 || jsFiles.length === 0) {
    throw new Error(`Expected built CSS and JS bundles in ${assetsDir}, found: ${assetFiles.join(", ")}`);
  }

  for (const file of [...cssFiles, ...jsFiles]) {
    const content = fs.readFileSync(path.join(assetsDir, file), "utf-8");
    if (SLOP_CYAN_REGEX.test(content)) {
      throw new Error(`Forbidden neon-cyan color found in built asset: assets/${file}`);
    }
  }

  return { indexHtml: fs.readFileSync(indexPath, "utf-8"), cssFiles, jsFiles };
}

function startStaticServer() {
  const simTopology = JSON.stringify(buildSimTopologyPayload());
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];

    if (urlPath === "/v1/topology") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(simTopology);
      return;
    }

    if (urlPath === "/healthz") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }

    const safeRel = path.normalize(urlPath === "/" ? "/index.html" : urlPath).replace(/^(\.\.[/\\])+/, "");
    let filePath = path.join(DIST_DIR, safeRel);
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      filePath = path.join(DIST_DIR, "index.html");
    }

    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (!address || typeof address === "string") {
        reject(new Error("Failed to bind ephemeral localhost port."));
        return;
      }
      resolve({ server, baseUrl: `http://127.0.0.1:${address.port}` });
    });
  });
}

async function verifyHttpAssets(baseUrl, indexHtml) {
  const rootResp = await fetch(`${baseUrl}/`);
  if (rootResp.status !== 200) {
    throw new Error(`GET / returned HTTP ${rootResp.status}`);
  }

  const topoResp = await fetch(`${baseUrl}/v1/topology`);
  if (topoResp.status !== 200) {
    throw new Error(`GET /v1/topology returned HTTP ${topoResp.status}`);
  }

  const assetRefs = [...indexHtml.matchAll(/(?:src|href)="(\/assets\/[^"]+)"/g)].map((m) => m[1]);
  if (assetRefs.length === 0) {
    throw new Error("No /assets/* references found in built index.html.");
  }

  for (const ref of assetRefs) {
    const resp = await fetch(`${baseUrl}${ref}`);
    if (resp.status !== 200) {
      throw new Error(`GET ${ref} returned HTTP ${resp.status}`);
    }
    const text = await resp.text();
    if (text.length === 0) {
      throw new Error(`Asset ${ref} returned empty body.`);
    }
  }
  return assetRefs.length;
}

async function runLightpandaCheck(baseUrl) {
  const probe = spawnSync("lightpanda", ["version"], { encoding: "utf-8" });
  if (probe.error || probe.status !== 0) {
    return { ran: false, reason: "lightpanda not installed on PATH" };
  }

  const lpVersion = (probe.stdout || "").trim();
  const { status, stdout: domHtml, stderr } = await new Promise((resolve, reject) => {
    const child = spawn(
      "lightpanda",
      [
        "fetch",
        "--dump",
        "html",
        "--fail-on-http-error",
        "--wait-selector",
        "[data-testid=\"torus-grid\"]",
        "--wait-ms",
        "6000",
        `${baseUrl}/`,
      ],
      { stdio: ["ignore", "pipe", "pipe"] }
    );
    let out = "";
    let err = "";
    child.stdout.setEncoding("utf-8");
    child.stderr.setEncoding("utf-8");
    child.stdout.on("data", (chunk) => {
      out += chunk;
    });
    child.stderr.on("data", (chunk) => {
      err += chunk;
    });
    child.on("error", reject);
    child.on("close", (code) => resolve({ status: code ?? 1, stdout: out, stderr: err }));
  });

  if (status !== 0) {
    throw new Error(
      `lightpanda fetch failed (exit=${status}): ${stderr.slice(0, 600)}`
    );
  }

  if (/\$level=fatal/i.test(stderr)) {
    throw new Error(`Lightpanda reported fatal JS/runtime error:\n${stderr}`);
  }

  const requiredMarkers = [
    "NKI Magic Box",
    "[SIMULATION / GATE-1 CPU DRY-RUN]",
    "SIMULATION MODE — NO TRN2 SILICON",
    "torus-grid",
    "torus-chip-15",
    "0 GiB HBM3e Used",
  ];
  for (const marker of requiredMarkers) {
    if (!domHtml.includes(marker)) {
      throw new Error(`Rendered DOM missing required marker: '${marker}'`);
    }
  }

  return { ran: true, version: lpVersion, domBytes: Buffer.byteLength(domHtml, "utf-8") };
}

async function main() {
  const { indexHtml, cssFiles, jsFiles } = assertDistIntegrity();
  const { server, baseUrl } = await startStaticServer();

  try {
    const verifiedRefs = await verifyHttpAssets(baseUrl, indexHtml);
    const lpResult = await runLightpandaCheck(baseUrl);
    console.log(
      JSON.stringify(
        {
          check: "dashboard_smoke",
          status: "PASS",
          css_bundles: cssFiles.length,
          js_bundles: jsFiles.length,
          http_assets_verified: verifiedRefs,
          zero_neon_cyan_verified: true,
          lightpanda: lpResult,
        },
        null,
        2
      )
    );
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

main().catch((err) => {
  console.error(`[dashboard_smoke] FAIL: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
