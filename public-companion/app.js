// Verified per-run evaluation metrics from evidence/metrics.csv (940 unique clips: 300 normal, 640 anomalous)
const RAW_RUNS = [
  { valve: "01", model: "AE", seed: "11", rule: "mean", normal: 100, anomaly: 120, tp: 41, fp: 19, ap: 0.6502617679496494, auc: 0.63525, recall: 0.3416666666666667, fpr: 0.19, recall_at_5pct: 0.15, macro_f1: 0.5416 },
  { valve: "01", model: "AE", seed: "11", rule: "top7", normal: 100, anomaly: 120, tp: 93, fp: 16, ap: 0.9029911696256894, auc: 0.8906666666666667, recall: 0.775, fpr: 0.16, recall_at_5pct: 0.4083333333333333, macro_f1: 0.8058 },
  { valve: "01", model: "AE", seed: "29", rule: "mean", normal: 100, anomaly: 120, tp: 31, fp: 17, ap: 0.6365757097635448, auc: 0.6175833333333334, recall: 0.25833333333333336, fpr: 0.17, recall_at_5pct: 0.125, macro_f1: 0.4785 },
  { valve: "01", model: "AE", seed: "29", rule: "top7", normal: 100, anomaly: 120, tp: 78, fp: 11, ap: 0.8897362440783507, auc: 0.8725833333333334, recall: 0.65, fpr: 0.11, recall_at_5pct: 0.4166666666666667, macro_f1: 0.7524 },
  { valve: "01", model: "AE", seed: "47", rule: "mean", normal: 100, anomaly: 120, tp: 34, fp: 20, ap: 0.655300574768409, auc: 0.6321666666666668, recall: 0.2833333333333333, fpr: 0.20, recall_at_5pct: 0.15, macro_f1: 0.5050 },
  { valve: "01", model: "AE", seed: "47", rule: "top7", normal: 100, anomaly: 120, tp: 85, fp: 15, ap: 0.895870803327428, auc: 0.8815833333333333, recall: 0.7083333333333334, fpr: 0.15, recall_at_5pct: 0.375, macro_f1: 0.7772 },
  { valve: "01", model: "PCA", seed: "PCA", rule: "mean", normal: 100, anomaly: 120, tp: 20, fp: 8, ap: 0.6085117261872746, auc: 0.57875, recall: 0.16666666666666666, fpr: 0.08, recall_at_5pct: 0.14166666666666666, macro_f1: 0.45020362828582 },
  { valve: "01", model: "PCA", seed: "PCA", rule: "top7", normal: 100, anomaly: 120, tp: 55, fp: 12, ap: 0.7913143205805762, auc: 0.7876666666666667, recall: 0.4583333333333333, fpr: 0.12, recall_at_5pct: 0.26666666666666666, macro_f1: 0.641943734015345 },

  { valve: "03", model: "AE", seed: "11", rule: "mean", normal: 100, anomaly: 120, tp: 25, fp: 8, ap: 0.6423673671623138, auc: 0.5768333333333334, recall: 0.20833333333333334, fpr: 0.08, recall_at_5pct: 0.09166666666666666, macro_f1: 0.4841 },
  { valve: "03", model: "AE", seed: "11", rule: "top7", normal: 100, anomaly: 120, tp: 27, fp: 9, ap: 0.657534570758169, auc: 0.6325000000000001, recall: 0.225, fpr: 0.09, recall_at_5pct: 0.13333333333333333, macro_f1: 0.4945 },
  { valve: "03", model: "AE", seed: "29", rule: "mean", normal: 100, anomaly: 120, tp: 25, fp: 8, ap: 0.64794276205247, auc: 0.579, recall: 0.20833333333333334, fpr: 0.08, recall_at_5pct: 0.14166666666666666, macro_f1: 0.4841 },
  { valve: "03", model: "AE", seed: "29", rule: "top7", normal: 100, anomaly: 120, tp: 26, fp: 11, ap: 0.658934452845285, auc: 0.6231666666666666, recall: 0.21666666666666667, fpr: 0.11, recall_at_5pct: 0.13333333333333333, macro_f1: 0.4812 },
  { valve: "03", model: "AE", seed: "47", rule: "mean", normal: 100, anomaly: 120, tp: 21, fp: 8, ap: 0.6412278609539981, auc: 0.5780833333333333, recall: 0.175, fpr: 0.08, recall_at_5pct: 0.10833333333333334, macro_f1: 0.4568 },
  { valve: "03", model: "AE", seed: "47", rule: "top7", normal: 100, anomaly: 120, tp: 28, fp: 8, ap: 0.6532801139161785, auc: 0.6344166666666666, recall: 0.23333333333333334, fpr: 0.08, recall_at_5pct: 0.10833333333333334, macro_f1: 0.5013 },
  { valve: "03", model: "PCA", seed: "PCA", rule: "mean", normal: 100, anomaly: 120, tp: 22, fp: 9, ap: 0.6258833533330013, auc: 0.5495833333333333, recall: 0.18333333333333332, fpr: 0.09, recall_at_5pct: 0.15, macro_f1: 0.460574256971975 },
  { valve: "03", model: "PCA", seed: "PCA", rule: "top7", normal: 100, anomaly: 120, tp: 28, fp: 10, ap: 0.6331378755284358, auc: 0.5765833333333332, recall: 0.23333333333333334, fpr: 0.10, recall_at_5pct: 0.125, macro_f1: 0.496364126043631 },

  { valve: "05", model: "AE", seed: "11", rule: "mean", normal: 100, anomaly: 400, tp: 31, fp: 10, ap: 0.8124598963465177, auc: 0.5457249999999999, recall: 0.0775, fpr: 0.10, recall_at_5pct: 0.0625, macro_f1: 0.2289 },
  { valve: "05", model: "AE", seed: "11", rule: "top7", normal: 100, anomaly: 400, tp: 100, fp: 14, ap: 0.862592823419182, auc: 0.67425, recall: 0.25, fpr: 0.14, recall_at_5pct: 0.1025, macro_f1: 0.3712 },
  { valve: "05", model: "AE", seed: "29", rule: "mean", normal: 100, anomaly: 400, tp: 33, fp: 12, ap: 0.807143669654631, auc: 0.5424249999999999, recall: 0.0825, fpr: 0.12, recall_at_5pct: 0.04, macro_f1: 0.2331 },
  { valve: "05", model: "AE", seed: "29", rule: "top7", normal: 100, anomaly: 400, tp: 91, fp: 14, ap: 0.8582214211253931, auc: 0.6752500000000001, recall: 0.2275, fpr: 0.14, recall_at_5pct: 0.0725, macro_f1: 0.3547 },
  { valve: "05", model: "AE", seed: "47", rule: "mean", normal: 100, anomaly: 400, tp: 48, fp: 15, ap: 0.8071227975996185, auc: 0.5386, recall: 0.12, fpr: 0.15, recall_at_5pct: 0.0575, macro_f1: 0.2640 },
  { valve: "05", model: "AE", seed: "47", rule: "top7", normal: 100, anomaly: 400, tp: 70, fp: 12, ap: 0.8582844743042302, auc: 0.6741249999999999, recall: 0.175, fpr: 0.12, recall_at_5pct: 0.09, macro_f1: 0.3147 },
  { valve: "05", model: "PCA", seed: "PCA", rule: "mean", normal: 100, anomaly: 400, tp: 34, fp: 11, ap: 0.8014428518830238, auc: 0.5191749999999999, recall: 0.085, fpr: 0.11, recall_at_5pct: 0.035, macro_f1: 0.236764854742383 },
  { valve: "05", model: "PCA", seed: "PCA", rule: "top7", normal: 100, anomaly: 400, tp: 54, fp: 11, ap: 0.8321931890659535, auc: 0.5962500000000001, recall: 0.135, fpr: 0.11, recall_at_5pct: 0.045, macro_f1: 0.28248417244498 }
];

// Exact valve-averaged AE macro-F1 from frozen companion summary
const AE_SEED_MEAN_F1 = {
  "01": { mean: 0.5083804287378, top7: 0.778477400718733 },
  "03": { mean: 0.475001056087963, top7: 0.492341009265812 },
  "05": { mean: 0.24199030669354, top7: 0.346851680294775 }
};

// Pipeline stages for Overview schematic
const PIPELINE_STAGES = [
  {
    id: "valve",
    num: "01",
    name: "Valve & Fluid Source",
    title: "Stage 01 — Mechanical & Fluid Acoustic Source",
    summary: "Valve actuation, seat impact, and fluid flow turbulence generate broadband and transient acoustic energy.",
    note: "Limitation: Public DCASE2020 MIMII labels only mark clip-level normal vs. anomalous; no physical fault mechanism (e.g., cavitation vs. wear) is annotated."
  },
  {
    id: "path",
    num: "02",
    name: "Propagation & Sensor",
    title: "Stage 02 — Acoustic Path, Room & Microphone Gain",
    summary: "Distance, reverberation, background machinery, and microphone preamp gain modulate the waveform before digitization.",
    note: "Confounding risk: A reconstruction model cannot distinguish an unusual valve from a louder recording path unless amplitude is controlled."
  },
  {
    id: "rms",
    num: "03",
    name: "RMS-0.05 & Log-Mel",
    title: "Stage 03 — Per-Clip RMS Matching (0.05) & 64-Band Log-Mel",
    summary: "16 kHz mono 10 s clips are RMS-normalized to 0.05 prior to 64-band log-Mel extraction, mathematically cancelling positive scalar digital gain.",
    note: "Scope: Cancels scalar gain without adding clipping, quantization noise, or operating-state shifts."
  },
  {
    id: "blocks",
    num: "04",
    name: "62 × 320 Reconstruction",
    title: "Stage 04 — 5-Frame Context Blocks & 16-D Bottleneck",
    summary: "Five consecutive frames form a 320-feature block (62 blocks per clip). Standardized on each valve's 150 normal fit clips. Dense AE (320-96-16-96-320) vs. Rank-16 PCA.",
    note: "Asset-specific fit: Each evaluation valve (01, 03, 05) uses its own normal reference; this is not zero-shot cross-asset transfer."
  },
  {
    id: "pooling",
    num: "05",
    name: "Mean vs. Top-7 Pooling",
    title: "Stage 05 — Temporal Residual Aggregation",
    summary: "Whole-clip mean averages all 62 block errors. Top-7 averages only the 7 highest-error blocks, isolating brief transient valve events.",
    note: "Result: Top-7 boosts AP (+0.1041 AE, +0.0736 PCA), but Valve 01 drives most of the averaged gain."
  },
  {
    id: "calib",
    num: "06",
    name: "Frozen 50-Clip Calibration",
    title: "Stage 06 — Order-Statistic Threshold (5th Highest / 50)",
    summary: "Each method's threshold is frozen at the 5th-highest score among 50 normal calibration clips (strict exceedance, targeting ~8-10% nominal tail).",
    note: "Operating outcome: FAIL — Valves 03 and 05 increase false alarms under Top-7, violating the every-valve criterion."
  }
];

// 2x2 Matched Evaluation Data (DEL-02 AE_PCA_DECISION.md)
const MATRIX_2X2 = [
  { model: "PCA16", pooling: "Mean", ap: 0.6786, auroc: 0.5492, macroF1: 0.3825, recall: 0.1450, precision: 0.7265, fpr: 0.0933, fnr: 0.8550, tp: "76", fp: "28", clipRecall: 0.1188 },
  { model: "PCA16", pooling: "Top 7", ap: 0.7522, auroc: 0.6535, macroF1: 0.4736, recall: 0.2756, precision: 0.7962, fpr: 0.1100, fnr: 0.7244, tp: "137", fp: "33", clipRecall: 0.2141 },
  { model: "AE", pooling: "Mean", ap: 0.7000, auroc: 0.5829, macroF1: 0.4085, recall: 0.1950, precision: 0.7166, fpr: 0.1300, fnr: 0.8050, tp: "96.33", fp: "39", clipRecall: 0.1505 },
  { model: "AE", pooling: "Top 7", ap: 0.8042, auroc: 0.7287, macroF1: 0.5392, recall: 0.3845, precision: 0.8231, fpr: 0.1222, fnr: 0.6155, tp: "199.33", fp: "36.67", clipRecall: 0.3115 }
];

// Paired Contrasts & Bootstrap CIs (2,000 draws) + Leave-ID01-Out
const CONTRASTS = [
  { label: "AE Top-7 − AE Mean", ap: 0.1041, apLo: 0.0831, apHi: 0.1226, rec: 0.1895, recLo: 0.1576, recHi: 0.2215, fpr: -0.0078, fprLo: -0.0311, fprHi: 0.0122, noId01Ap: 0.0318, noId01Rec: 0.0760, noId01Fpr: 0.0117 },
  { label: "PCA Top-7 − PCA Mean", ap: 0.0736, apLo: 0.0537, apHi: 0.0913, rec: 0.1306, recLo: 0.1011, recHi: 0.1639, fpr: 0.0167, fprLo: -0.0033, fprHi: 0.0400, noId01Ap: 0.0190, noId01Rec: 0.0500, noId01Fpr: 0.0050 },
  { label: "AE Mean − PCA Mean", ap: 0.0214, apLo: 0.0083, apHi: 0.0329, rec: 0.0500, recLo: 0.0250, recHi: 0.0760, fpr: 0.0367, fprLo: 0.0133, fprHi: 0.0611, noId01Ap: 0.0112, noId01Rec: 0.0161, noId01Fpr: 0.0017 },
  { label: "AE Top-7 − PCA Top-7", ap: 0.0519, apLo: 0.0362, apHi: 0.0662, rec: 0.1090, recLo: 0.0817, recHi: 0.1366, fpr: 0.0122, fprLo: -0.0044, fprHi: 0.0300, noId01Ap: 0.0240, noId01Rec: 0.0421, noId01Fpr: 0.0083 },
  { label: "Pooling Interaction (AE − PCA)", ap: 0.0305, apLo: 0.0163, apHi: 0.0463, rec: 0.0590, recLo: 0.0209, recHi: 0.0940, fpr: -0.0244, fprLo: -0.0500, fprHi: -0.0011, noId01Ap: 0.0128, noId01Rec: 0.0260, noId01Fpr: 0.0067 }
];

// Gain sensitivity data (4 dev valves 00/02/04/06, 879 clips, 3 AE seeds)
const GAIN_POINTS = [
  { db: -6, rawFpr: 36.08, rmsFpr: 12.00 },
  { db: 0, rawFpr: 11.50, rmsFpr: 12.00 },
  { db: 6, rawFpr: 44.33, rmsFpr: 12.00 }
];

// ---------------- Theme Controller ----------------
function initTheme() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const btn = document.getElementById("theme-toggle");
  const label = document.getElementById("theme-label");
  if (!meta || !btn || !label) return;

  const getSystemDark = () => window.matchMedia("(prefers-color-scheme: dark)").matches;
  const getRenderedTheme = () => {
    const content = meta.getAttribute("content");
    if (content === "dark" || content === "light") return content;
    return getSystemDark() ? "dark" : "light";
  };

  function syncButton() {
    const current = getRenderedTheme();
    const isDark = current === "dark";
    label.textContent = isDark ? "Light mode" : "Dark mode";
    btn.setAttribute("aria-pressed", String(isDark));
  }

  btn.addEventListener("click", () => {
    const current = getRenderedTheme();
    const target = current === "dark" ? "light" : "dark";
    const sysDark = getSystemDark();
    const sys = sysDark ? "dark" : "light";

    try {
      if (target === sys) {
        localStorage.removeItem("color-scheme");
        meta.setAttribute("content", "light dark");
      } else {
        localStorage.setItem("color-scheme", target);
        meta.setAttribute("content", target);
      }
    } catch {
      meta.setAttribute("content", target);
    }
    syncButton();
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") {
      meta.setAttribute("content", e.newValue ?? "light dark");
      syncButton();
    }
  });

  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncButton);
  syncButton();
}

// ---------------- Accessible Tabs ----------------
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(tab, focusTab = false) {
    tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
    });

    panels.forEach((p) => {
      const match = p.getAttribute("aria-labelledby") === tab.id;
      if (match) {
        p.removeAttribute("hidden");
        p.tabIndex = 0;
      } else {
        p.setAttribute("hidden", "until-found");
        p.removeAttribute("tabindex");
      }
    });

    if (focusTab) {
      tab.focus();
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        activateTab(tabs[nextIdx], true);
      }
    });
  });

  panels.forEach((panel) => {
    panel.addEventListener("beforematch", () => {
      const tab = document.getElementById(panel.getAttribute("aria-labelledby"));
      if (tab) activateTab(tab);
    });
  });
}

// ---------------- Overview Pipeline Schematic ----------------
function initPipeline() {
  const track = document.getElementById("pipeline-track");
  const detail = document.getElementById("pipeline-detail");
  if (!track || !detail) return;

  function renderDetail(stage) {
    detail.innerHTML = `
      <div class="pipe-detail-title">${stage.title}</div>
      <p>${stage.summary}</p>
      <p>${stage.note}</p>
    `;
  }

  track.innerHTML = PIPELINE_STAGES.map(
    (s, i) => `
      <button type="button" class="pipe-step" data-stage="${s.id}" aria-pressed="${i === 0 ? "true" : "false"}">
        <span class="pipe-num">STEP ${s.num}</span>
        <span class="pipe-name">${s.name}</span>
      </button>
    `
  ).join("");

  const buttons = Array.from(track.querySelectorAll(".pipe-step"));
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const stage = PIPELINE_STAGES.find((s) => s.id === btn.dataset.stage);
      if (!stage) return;
      buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderDetail(stage);
    });
  });

  renderDetail(PIPELINE_STAGES[0]);
}

// ---------------- Evaluation Explorer ----------------
function getAggregateRows(modelSelection) {
  const valves = ["01", "03", "05"];
  const rules = ["mean", "top7"];
  const out = [];

  for (const v of valves) {
    for (const r of rules) {
      let subset;
      if (modelSelection === "AE_MEAN") {
        subset = RAW_RUNS.filter((x) => x.valve === v && x.model === "AE" && x.rule === r);
      } else if (modelSelection.startsWith("AE_")) {
        const seed = modelSelection.split("_")[1];
        subset = RAW_RUNS.filter((x) => x.valve === v && x.model === "AE" && x.seed === seed && x.rule === r);
      } else {
        subset = RAW_RUNS.filter((x) => x.valve === v && x.model === "PCA" && x.rule === r);
      }

      const n = subset.length;
      const avg = (k) => subset.reduce((acc, row) => acc + row[k], 0) / n;
      const macroF1 = modelSelection === "AE_MEAN" ? AE_SEED_MEAN_F1[v][r] : avg("macro_f1");

      out.push({
        valve: v,
        rule: r,
        normal: subset[0].normal,
        anomaly: subset[0].anomaly,
        tp: avg("tp"),
        fp: avg("fp"),
        ap: avg("ap"),
        auc: avg("auc"),
        recall: avg("recall"),
        fpr: avg("fpr"),
        recall_at_5pct: avg("recall_at_5pct"),
        macro_f1: macroF1
      });
    }
  }
  return out;
}

function initEvalExplorer() {
  const modelEl = document.getElementById("eval-model");
  const metricEl = document.getElementById("eval-metric");
  const valveEl = document.getElementById("eval-valve");
  const chartEl = document.getElementById("eval-chart");
  const tbodyEl = document.getElementById("eval-tbody");
  const interpEl = document.getElementById("eval-interpretation");
  if (!modelEl || !metricEl || !valveEl || !chartEl || !tbodyEl || !interpEl) return;

  const pctMetrics = new Set(["recall", "fpr", "recall_at_5pct"]);

  function fmt(metric, val) {
    return pctMetrics.has(metric) ? `${(val * 100).toFixed(2)}%` : val.toFixed(4);
  }

  function fmtDelta(metric, d) {
    const sign = d >= 0 ? "+" : "−";
    const abs = Math.abs(d);
    return pctMetrics.has(metric) ? `${sign}${(abs * 100).toFixed(2)} pp` : `${sign}${abs.toFixed(4)}`;
  }

  function render() {
    const modelSel = modelEl.value;
    const metric = metricEl.value;
    const valveFilter = valveEl.value;
    const rows = getAggregateRows(modelSel);
    const valves = valveFilter === "ALL" ? ["01", "03", "05"] : [valveFilter];

    // Render Table
    tbodyEl.innerHTML = valves
      .map((v) => {
        const m = rows.find((r) => r.valve === v && r.rule === "mean");
        const t = rows.find((r) => r.valve === v && r.rule === "top7");
        const delta = t[metric] - m[metric];
        const isFpr = metric === "fpr";
        const deltaGood = isFpr ? delta <= 0 : delta >= 0;
        const opPass = t.recall > m.recall && t.fpr <= m.fpr;

        return `
          <tr>
            <th>Valve ${v}</th>
            <td class="num" data-label="Support">${m.normal} / ${m.anomaly}</td>
            <td class="num" data-label="Mean">${fmt(metric, m[metric])}</td>
            <td class="num" data-label="Top-7">${fmt(metric, t[metric])}</td>
            <td class="num ${deltaGood ? "pos" : "neg"}" data-label="Delta">${fmtDelta(metric, delta)}</td>
            <td class="num" data-label="Top-7 TP / FP">${t.tp.toFixed(1).replace(/\.0$/, "")} / ${t.fp.toFixed(1).replace(/\.0$/, "")}</td>
            <td data-label="Op Criterion"><span class="badge ${opPass ? "badge-pass" : "badge-fail"}">${opPass ? "PASS" : "FAIL"}</span></td>
          </tr>
        `;
      })
      .join("");

    // Render SVG Chart with gridlines and ticks
    const width = 760;
    const leftPad = 110;
    const rightPad = 90;
    const plotW = width - leftPad - rightPad;
    const rowH = 92;
    const topPad = 24;
    const height = topPad + valves.length * rowH + 34;

    const ticks = [0, 0.25, 0.5, 0.75, 1.0];
    const gridSvg = ticks
      .map((tk) => {
        const x = leftPad + tk * plotW;
        const label = pctMetrics.has(metric) ? `${Math.round(tk * 100)}%` : tk.toFixed(2);
        return `
          <line x1="${x}" y1="${topPad - 6}" x2="${x}" y2="${height - 28}" stroke="var(--border-hairline)" stroke-dasharray="${tk === 0 ? "none" : "3 3"}" />
          <text x="${x}" y="${height - 10}" text-anchor="middle" fill="var(--text-muted)" font-size="11" font-family="var(--font-mono)">${label}</text>
        `;
      })
      .join("");

    const barsSvg = valves
      .map((v, idx) => {
        const m = rows.find((r) => r.valve === v && r.rule === "mean");
        const t = rows.find((r) => r.valve === v && r.rule === "top7");
        const y0 = topPad + idx * rowH;
        const wM = Math.max(2, m[metric] * plotW);
        const wT = Math.max(2, t[metric] * plotW);

        return `
          <text x="8" y="${y0 + 20}" fill="var(--text-primary)" font-size="13" font-weight="600">Valve ${v}</text>
          <text x="8" y="${y0 + 48}" fill="var(--text-muted)" font-size="11" font-family="var(--font-mono)">${m.normal}N / ${m.anomaly}A</text>

          <rect x="${leftPad}" y="${y0 + 6}" width="${wM}" height="22" rx="4" fill="var(--series-mean)" />
          <text x="${leftPad + wM + 8}" y="${y0 + 21}" fill="var(--text-secondary)" font-size="12" font-family="var(--font-mono)">Mean: ${fmt(metric, m[metric])}</text>

          <rect x="${leftPad}" y="${y0 + 34}" width="${wT}" height="22" rx="4" fill="var(--series-top7)" />
          <text x="${leftPad + wT + 8}" y="${y0 + 49}" fill="var(--text-primary)" font-size="12" font-weight="700" font-family="var(--font-mono)">Top-7: ${fmt(metric, t[metric])}</text>
        `;
      })
      .join("");

    chartEl.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Per-valve mean vs top-7 comparison chart">
        ${gridSvg}
        ${barsSvg}
      </svg>
    `;

    // Interpretation text
    const messages = {
      ap: "Average Precision (AP) measures precision-recall ranking across all thresholds on each valve's own score scale. Top-7 improves AP on all three valves, led by Valve 01 (+0.2488 under AE), but AP does not set a deployable operating threshold.",
      auc: "ROC AUC summarizes rank separation between normal and anomalous clips. Valve 01 reaches 0.8816 (AE Top-7), whereas Valve 03 stays near 0.6300.",
      recall: "Frozen anomaly recall at the 5th-highest normal calibration cutoff. Valve 01 improves sharply (29.44% → 71.11% AE), while Valve 03 (22.50%) and Valve 05 (21.75%) remain low.",
      fpr: "Lower False Alarm Rate (FPR) is better. Under AE 3-seed mean, Valve 03 (+1.33 pp) and Valve 05 (+1.00 pp) increase false alarms under Top-7, causing the prespecified every-valve operating criterion to FAIL.",
      recall_at_5pct: "Retrospective recall at ≤5% FPR (oracle threshold). Even with oracle thresholding, Valves 03 (~12.5%) and 05 (~8.8%) show limited separability.",
      macro_f1: "Macro-F1 balances normal and anomalous classes at the frozen calibration threshold. Valve 05 appears lower due to 100 normal vs. 400 anomalous class imbalance."
    };
    interpEl.textContent = messages[metric] || "";
  }

  modelEl.addEventListener("change", render);
  metricEl.addEventListener("change", render);
  valveEl.addEventListener("change", render);
  render();
}

// ---------------- 2x2 & Paired Contrasts ----------------
function initContrasts() {
  const matrixBody = document.getElementById("matrix-2x2-tbody");
  const contrastChart = document.getElementById("contrast-chart");
  const contrastBody = document.getElementById("contrast-tbody");
  const modeBtns = Array.from(document.querySelectorAll("[data-contrast-mode]"));
  if (!matrixBody || !contrastChart || !contrastBody) return;

  matrixBody.innerHTML = MATRIX_2X2.map(
    (r) => `
      <tr>
        <th>${r.model} · ${r.pooling}</th>
        <td class="num" data-label="AP">${r.ap.toFixed(4)}</td>
        <td class="num" data-label="AUROC">${r.auroc.toFixed(4)}</td>
        <td class="num" data-label="Macro-F1">${r.macroF1.toFixed(4)}</td>
        <td class="num" data-label="Recall">${(r.recall * 100).toFixed(2)}%</td>
        <td class="num" data-label="Precision">${(r.precision * 100).toFixed(2)}%</td>
        <td class="num" data-label="FPR">${(r.fpr * 100).toFixed(2)}%</td>
        <td class="num" data-label="Expected TP / FP">${r.tp} / ${r.fp}</td>
      </tr>
    `
  ).join("");

  let currentMode = "all";

  function renderContrasts() {
    contrastBody.innerHTML = CONTRASTS.map((c) => {
      const ap = currentMode === "all" ? c.ap : c.noId01Ap;
      const rec = currentMode === "all" ? c.rec : c.noId01Rec;
      const fpr = currentMode === "all" ? c.fpr : c.noId01Fpr;
      const ciText = currentMode === "all" ? `[${c.apLo.toFixed(4)}, ${c.apHi.toFixed(4)}]` : "Leave-ID01-Out (2 valves)";
      return `
        <tr>
          <th>${c.label}</th>
          <td class="num ${ap >= 0 ? "pos" : "neg"}" data-label="Δ AP">${ap >= 0 ? "+" : ""}${ap.toFixed(4)}</td>
          <td class="num" data-label="95% Bootstrap / Scope">${ciText}</td>
          <td class="num ${rec >= 0 ? "pos" : "neg"}" data-label="Δ Recall">${rec >= 0 ? "+" : ""}${(rec * 100).toFixed(2)} pp</td>
          <td class="num ${fpr <= 0 ? "pos" : "neg"}" data-label="Δ FPR">${fpr >= 0 ? "+" : ""}${(fpr * 100).toFixed(2)} pp</td>
        </tr>
      `;
    }).join("");

    // SVG Forest Plot for Δ AP
    const width = 760;
    const leftPad = 230;
    const rightPad = 70;
    const plotW = width - leftPad - rightPad;
    const maxVal = 0.14;
    const toX = (v) => leftPad + (v / maxVal) * plotW;
    const rowH = 44;
    const topPad = 22;
    const height = topPad + CONTRASTS.length * rowH + 34;

    const ticks = [0, 0.04, 0.08, 0.12];
    const grid = ticks
      .map((t) => {
        const x = toX(t);
        return `
          <line x1="${x}" y1="${topPad - 6}" x2="${x}" y2="${height - 28}" stroke="var(--border-hairline)" stroke-dasharray="${t === 0 ? "none" : "3 3"}" />
          <text x="${x}" y="${height - 10}" text-anchor="middle" fill="var(--text-muted)" font-size="11" font-family="var(--font-mono)">+${t.toFixed(2)}</text>
        `;
      })
      .join("");

    const rowsSvg = CONTRASTS.map((c, i) => {
      const y = topPad + i * rowH + 18;
      const val = currentMode === "all" ? c.ap : c.noId01Ap;
      const xVal = toX(val);
      const ciSvg =
        currentMode === "all"
          ? `<line x1="${toX(c.apLo)}" y1="${y}" x2="${toX(c.apHi)}" y2="${y}" stroke="var(--accent-primary)" stroke-width="3" stroke-linecap="round" opacity="0.45" />`
          : "";
      return `
        <text x="8" y="${y + 4}" fill="var(--text-primary)" font-size="12.5" font-weight="500">${c.label}</text>
        ${ciSvg}
        <circle cx="${xVal}" cy="${y}" r="5.5" fill="var(--accent-primary)" />
        <text x="${xVal + 10}" y="${y + 4}" fill="var(--text-primary)" font-size="12" font-family="var(--font-mono)" font-weight="600">+${val.toFixed(4)}</text>
      `;
    }).join("");

    contrastChart.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Paired contrast Delta AP forest plot">
        ${grid}
        ${rowsSvg}
      </svg>
    `;
  }

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentMode = btn.dataset.contrastMode;
      modeBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderContrasts();
    });
  });

  renderContrasts();
}

// ---------------- Interactive Gain Chart ----------------
function initGainChart() {
  const container = document.getElementById("gain-svg-chart");
  const toggleRaw = document.getElementById("toggle-raw-gain");
  const toggleRms = document.getElementById("toggle-rms-gain");
  if (!container || !toggleRaw || !toggleRms) return;

  function render() {
    const showRaw = toggleRaw.checked;
    const showRms = toggleRms.checked;
    const width = 700;
    const height = 270;
    const padL = 62;
    const padR = 40;
    const padT = 26;
    const padB = 42;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const xMap = { "-6": padL + 40, "0": padL + plotW / 2, "6": padL + plotW - 40 };
    const yMax = 50;
    const toY = (v) => padT + plotH - (v / yMax) * plotH;

    const yTicks = [0, 10, 20, 30, 40, 50];
    const grid = yTicks
      .map((t) => {
        const y = toY(t);
        return `
          <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--border-hairline)" stroke-dasharray="${t === 0 ? "none" : "3 3"}" />
          <text x="${padL - 10}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="11" font-family="var(--font-mono)">${t}%</text>
        `;
      })
      .join("");

    const xLabels = GAIN_POINTS.map(
      (p) => `<text x="${xMap[String(p.db)]}" y="${height - 14}" text-anchor="middle" fill="var(--text-secondary)" font-size="12" font-family="var(--font-mono)">${p.db > 0 ? `+${p.db}` : p.db} dB</text>`
    ).join("");

    let seriesSvg = "";
    if (showRaw) {
      const pts = GAIN_POINTS.map((p) => `${xMap[String(p.db)]},${toY(p.rawFpr)}`).join(" ");
      seriesSvg += `<polyline fill="none" stroke="var(--series-raw)" stroke-width="3" points="${pts}" />`;
      seriesSvg += GAIN_POINTS.map(
        (p) => `
          <circle cx="${xMap[String(p.db)]}" cy="${toY(p.rawFpr)}" r="5.5" fill="var(--series-raw)" />
          <text x="${xMap[String(p.db)]}" y="${toY(p.rawFpr) - 11}" text-anchor="middle" fill="var(--series-raw)" font-size="12" font-weight="700" font-family="var(--font-mono)">${p.rawFpr.toFixed(2)}%</text>
        `
      ).join("");
    }
    if (showRms) {
      const pts = GAIN_POINTS.map((p) => `${xMap[String(p.db)]},${toY(p.rmsFpr)}`).join(" ");
      seriesSvg += `<polyline fill="none" stroke="var(--series-top7)" stroke-width="3" points="${pts}" />`;
      seriesSvg += GAIN_POINTS.map(
        (p) => `
          <circle cx="${xMap[String(p.db)]}" cy="${toY(p.rmsFpr)}" r="5.5" fill="var(--series-top7)" />
          <text x="${xMap[String(p.db)]}" y="${toY(p.rmsFpr) + 18}" text-anchor="middle" fill="var(--series-top7)" font-size="12" font-weight="700" font-family="var(--font-mono)">${p.rmsFpr.toFixed(2)}%</text>
        `
      ).join("");
    }

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="False alarm rate across -6, 0, and +6 dB digital gain for raw amplitude vs RMS-0.05 matching">
        ${grid}
        ${xLabels}
        ${seriesSvg}
      </svg>
    `;
  }

  toggleRaw.addEventListener("change", render);
  toggleRms.addEventListener("change", render);
  render();
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  initPipeline();
  initEvalExplorer();
  initContrasts();
  initGainChart();
});
