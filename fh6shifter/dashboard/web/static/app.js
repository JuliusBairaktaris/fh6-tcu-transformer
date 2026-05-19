/* FH6 Shifter Dashboard — vanilla JS controller.
 *
 * Layers:
 *   - api: REST helpers
 *   - sockets: /ws/status + /ws/logs/{name}
 *   - state: last-snapshot mirror
 *   - render: per-panel updaters reading from state
 *   - controls: button wiring
 */

const API = {
  async get(path) {
    const r = await fetch(path);
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    return r.json();
  },
  async post(path, body) {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body !== undefined ? JSON.stringify(body) : null,
    });
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    return r.json();
  },
  async put(path, body) {
    const r = await fetch(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      const t = await r.text().catch(() => "");
      throw new Error(`${path}: HTTP ${r.status} ${t}`);
    }
    return r.json();
  },
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  processes: [],
  telemetry: null,
  infer: null,
  train: null,
  selectedCar: null,
  trainingSeries: { t: [], loss: [], alpha: [] },
  activeLogTab: "telemetry",
  logFilter: "",
  // Per-car UI memory:
  //   pendingClear[ord]: the override value that was just cleared. Displayed
  //     as "auto: N (override cleared)" until the next pollHeavy round
  //     confirms cars.json no longer has the override.
  //   dismissedPromotes[ord]: cars for which the user dismissed the
  //     auto-exceeds-override prompt this session. Avoids re-prompting
  //     until they refresh.
  pendingClear: {},
  dismissedPromotes: new Set(),
};

// ---------------------------------------------------------------------------
// rAF-batched render scheduler
//
// WebSocket messages arrive faster than 60 Hz can usefully repaint. Multiple
// status pushes per frame would each trigger reflows on the same panels.
// We coalesce: callbacks mutate state synchronously and add the affected
// panel keys to `dirty`; a single requestAnimationFrame flushes the union.
// Latency cost: one frame (~16 ms). Worth it.
// ---------------------------------------------------------------------------

const PANELS = {};   // panel name -> render function, registered below
const dirty = new Set();
let rafHandle = 0;

// INVARIANT: markDirty accepts only panel name strings. Data must flow
// through `state` and be read by the renderer at flush time. If you find
// yourself wanting to pass a value here, put it on `state` first --
// otherwise the closure captures stale data when bursts arrive faster
// than one frame.
function markDirty(...names) {
  for (const n of names) dirty.add(n);
  if (rafHandle) return;
  rafHandle = requestAnimationFrame(flushDirty);
}

function flushDirty() {
  rafHandle = 0;
  const todo = Array.from(dirty);
  dirty.clear();
  for (const name of todo) {
    const fn = PANELS[name];
    if (fn) {
      try { fn(); } catch (e) { /* keep flushing other panels */ }
    }
  }
}

// ---------------------------------------------------------------------------
// Toast
// ---------------------------------------------------------------------------

const toast = (msg, kind = "") => {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className = `toast ${kind}`;
  el.hidden = false;
  setTimeout(() => { el.hidden = true; }, 2200);
};

// ---------------------------------------------------------------------------
// Render: process pills + mode
// ---------------------------------------------------------------------------

function renderPills(processes) {
  state.processes = processes || [];
  const wrap = document.getElementById("processPills");
  for (const proc of state.processes) {
    const pill = wrap.querySelector(`.pill[data-name="${proc.name}"]`);
    if (!pill) continue;
    pill.dataset.state = proc.state;
    pill.querySelector(".pill-state").textContent = proc.state;
  }
}

function renderMode(inferStatus) {
  const el = document.getElementById("modeState");
  const engageBtn = document.getElementById("rlEngageBtn");
  const disengageBtn = document.getElementById("rlDisengageBtn");
  if (!inferStatus) {
    el.textContent = "—"; el.dataset.mode = "";
    engageBtn.hidden = true; disengageBtn.hidden = true;
    return;
  }
  if (inferStatus.rl_enabled) {
    // Tri-state: 0=OBSERVING, 1=PROPOSING, 2=DRIVING
    const labels = ["OBSERVING", "PROPOSING", "DRIVING"];
    const mode = Math.max(0, Math.min(2, inferStatus.mode | 0));
    el.textContent = labels[mode];
    el.dataset.mode = labels[mode];
    // Engage button visible in PROPOSING; Disengage in DRIVING.
    engageBtn.hidden = (mode !== 1);
    disengageBtn.hidden = (mode !== 2);
  } else {
    const isActive = inferStatus.mode === 1;
    el.textContent = isActive ? "ACTIVE" : "OBSERVING";
    el.dataset.mode = isActive ? "ACTIVE" : "OBSERVING";
    engageBtn.hidden = true; disengageBtn.hidden = true;
  }
}

// ---------------------------------------------------------------------------
// Render: current car
// ---------------------------------------------------------------------------

function renderCurrentCar(inferStatus) {
  const s = inferStatus || {};
  const setText = (id, v) => { document.getElementById(id).textContent = v ?? "—"; };
  setText("currentCarOrdinal", s.car_ordinal ? `#${s.car_ordinal}` : "");
  setText("ccName", s.car_name || "—");
  setText("ccClass", s.car_performance_index ? `${classLetter(s.car_class)} / ${s.car_performance_index}`
                                              : (s.car_class != null ? classLetter(s.car_class) : "—"));
  setText("ccDrivetrain", drivetrainLabel(s.drivetrain_type));
  setText("ccCyl", s.num_cylinders ?? "—");
  setText("ccRedline", s.max_rpm ? `${Math.round(s.max_rpm)}` : "—");
  setText("ccIdle", s.idle_rpm ? `${Math.round(s.idle_rpm)}` : "—");
  // Peak power RPM is what the reward bands key off (under_rev_up,
  // downshift_landing) and what optimal_gear_at_speed targets. Cold
  // start shows 0.85 * max_rpm until the binned-median estimator
  // refines it from torque-curve samples (see per_car_state.py).
  setText("ccPeakPower", s.peak_power_rpm_est
    ? `${Math.round(s.peak_power_rpm_est)}`
    : "—");
  setText("ccMinutes", s.session_seconds_on_car != null
    ? (s.session_seconds_on_car / 60).toFixed(1) : "—");
  // LoRA-head specialization. Cross-references the cars cache built by
  // renderCars (which reads /api/cars). A non-zero specialization norm
  // means the model has accumulated a per-car adapter delta on
  // head_shift (docs/ARCHITECTURE.md §3.1). Cold start / brand-new car
  // shows "—".
  const carRow = (state.cars || []).find((c) => c.car_ordinal === s.car_ordinal);
  if (carRow && carRow.has_lora_head) {
    setText("ccLora", `specialized (${carRow.lora_row_norm.toFixed(3)})`);
  } else if (carRow) {
    setText("ccLora", carRow.lora_row_norm != null ? `— (${carRow.lora_row_norm.toFixed(3)})` : "—");
  } else {
    setText("ccLora", "—");
  }
  // Mode label must mirror the top-bar pill's tri-state logic when RL
  // is enabled. Legacy supervised path only ever sees mode ∈ {0, 1}.
  let modeLabel = "—";
  if (s.mode != null) {
    if (s.rl_enabled) {
      modeLabel = ["OBSERVING", "PROPOSING", "DRIVING"][s.mode | 0] || "?";
    } else {
      modeLabel = s.mode === 1 ? "ACTIVE" : "OBSERVING";
    }
  }
  setText("ccMode", modeLabel);
}

const classLetter = (i) => ["D","C","B","A","S1","S2","X","P"][i] ?? "?";
const drivetrainLabel = (i) => ({0:"FWD",1:"RWD",2:"AWD"}[i] ?? "—");
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[c]));

// ---------------------------------------------------------------------------
// Gear-cell rendering: three documented states
//   1. "auto: N"                    -- no override; auto detected N
//   2. "override: M"                -- user override active
//   3. "auto: N (override cleared)" -- transient client-side state right
//                                       after the user clicked Clear, before
//                                       the next poll round confirms.
//   Plus: "—" when nothing is known yet.
//
// When auto > override the cell is decorated with a warn badge AND a
// session-level promote prompt fires (see maybePromptPromotions).
// ---------------------------------------------------------------------------

function buildGearCell(c) {
  const ord = c.car_ordinal;
  const auto = c.auto_gear_count || 0;
  const override = c.override_gear_count || 0;
  const cleared = state.pendingClear[ord];   // value just cleared (number) or undefined

  const wrap = document.createElement("span");
  wrap.className = "gear-cell";

  if (cleared !== undefined && !override) {
    // Transient state #3
    const num = document.createElement("span");
    num.className = "gear-num";
    num.textContent = auto || "—";
    const tag = document.createElement("span");
    tag.className = "gear-tag cleared";
    tag.textContent = `override ${cleared} cleared`;
    wrap.append(num, tag);
    return wrap;
  }

  if (override > 0) {
    // State #2
    const num = document.createElement("span");
    num.className = "gear-num";
    num.textContent = override;
    const tag = document.createElement("span");
    tag.className = "gear-tag override";
    tag.textContent = "override";
    wrap.append(num, tag);
    if (auto > override) {
      const warn = document.createElement("span");
      warn.className = "gear-tag warn";
      warn.title = `auto-detected ${auto}`;
      warn.textContent = `auto ${auto}`;
      wrap.append(warn);
    }
    const clearBtn = document.createElement("button");
    clearBtn.className = "gear-action";
    clearBtn.textContent = "clear";
    clearBtn.title = "Drop the override; auto-detect will take over";
    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      doClearOverride(ord, override);
    });
    wrap.append(clearBtn);
    return wrap;
  }

  // State #1 (or unknown)
  const num = document.createElement("span");
  num.className = "gear-num";
  num.textContent = auto || "—";
  if (auto > 0) {
    const tag = document.createElement("span");
    tag.className = "gear-tag auto";
    tag.textContent = "auto";
    wrap.append(num, tag);
    const promoteBtn = document.createElement("button");
    promoteBtn.className = "gear-action";
    promoteBtn.textContent = "→ override";
    promoteBtn.title = "Pin this value in cars.json so auto-detection can't change it";
    promoteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      doPromoteAuto(ord);
    });
    wrap.append(promoteBtn);
  } else {
    wrap.append(num);
  }
  return wrap;
}

async function doPromoteAuto(ord) {
  try {
    await API.post(`/api/cars/${ord}/promote_auto`);
    toast(`Car ${ord}: auto value promoted to override`, "ok");
    delete state.pendingClear[ord];
    state.dismissedPromotes.delete(ord);
    pollHeavy();
  } catch (e) {
    toast(`Promote failed: ${e.message}`, "error");
  }
}

async function doClearOverride(ord, prev) {
  try {
    await API.post(`/api/cars/${ord}/clear_override`);
    state.pendingClear[ord] = prev;
    state.dismissedPromotes.delete(ord);
    toast(`Car ${ord}: override cleared`, "ok");
    pollHeavy();
    // The "(override cleared)" transient state should be visible but
    // not permanent. After 4 s, drop the flag and re-poll so the cell
    // settles into plain "auto: N".
    setTimeout(() => {
      delete state.pendingClear[ord];
      pollHeavy();
    }, 4000);
  } catch (e) {
    toast(`Clear failed: ${e.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// Promote prompt
//   Fires (once per session per car) when the auto value exceeds the active
//   override. Uses a richer toast with Promote / Dismiss buttons rather
//   than silently promoting.
// ---------------------------------------------------------------------------

function maybePromptPromotions(cars) {
  for (const c of cars) {
    if (!c.auto_exceeds_override) continue;
    if (state.dismissedPromotes.has(c.car_ordinal)) continue;
    promptPromote(c);
    // Only one prompt at a time; the rest queue up on subsequent polls.
    break;
  }
}

function promptPromote(c) {
  const t = document.getElementById("toast");
  t.className = "toast prompt";
  t.hidden = false;
  t.innerHTML = "";
  const msg = document.createElement("span");
  msg.textContent = `Car ${c.car_ordinal}: auto-detected ${c.auto_gear_count} gears but override is ${c.override_gear_count}.`;
  const actions = document.createElement("span");
  actions.className = "prompt-actions";
  const yes = document.createElement("button");
  yes.textContent = "Promote";
  yes.addEventListener("click", async () => {
    await doPromoteAuto(c.car_ordinal);
    t.hidden = true;
  });
  const no = document.createElement("button");
  no.textContent = "Dismiss";
  no.addEventListener("click", () => {
    state.dismissedPromotes.add(c.car_ordinal);
    t.hidden = true;
  });
  actions.append(yes, no);
  t.append(msg, actions);
  // No auto-dismiss; the user must decide.
}

// ---------------------------------------------------------------------------
// Render: live telemetry
// ---------------------------------------------------------------------------

let liveCounter = 0;
function renderLive(inferStatus, telemetryStatus) {
  liveCounter++;
  // throttle redraws to ~10 Hz (status pushes are 4 Hz already)
  const s = inferStatus || {};
  document.getElementById("rpmText").textContent = Math.round(s.rpm || 0);
  document.getElementById("rpmMax").textContent = Math.round(s.max_rpm || 0);
  document.getElementById("gearText").textContent = formatGear(s.gear);
  document.getElementById("speedText").textContent = (s.speed != null) ? (s.speed * 3.6).toFixed(0) : "—";
  document.getElementById("inRace").textContent = s.in_race ? "yes" : "no";
  // Rev-limit (under-load, learned from WOT samples). Source is the
  // telemetry status payload, not the inference one, because the
  // telemetry process is the sole writer of per_car_state.
  const t = telemetryStatus || {};
  const revLimit = t.observed_rev_limit_rpm || 0;
  const revVerified = !!t.rev_limit_verified;
  const revText = revLimit > 0 ? `${Math.round(revLimit)} RPM` : "—";
  const revBadge = revVerified ? " ✓ verified" : (revLimit > 0 ? " (learning)" : "");
  document.getElementById("revLimitText").textContent = revText;
  document.getElementById("revLimitVerified").textContent = revBadge;
  // Optimal gear at current speed -- live mirror of the
  // gear_delta_from_optimal feature the model sees. Comes from the
  // inference status payload (computed via features._optimal_gear_at_speed
  // with the car's empirical rpm_per_speed). Shows "—" when ratios
  // are sparse (cold start) or current gear isn't known yet.
  const optimalGear = s.optimal_gear || 0;
  const currentGear = (typeof s.gear === "number") ? s.gear : 0;
  const optimalEl = document.getElementById("optimalGearText");
  const deltaEl = document.getElementById("gearDeltaText");
  if (optimalGear > 0 && currentGear >= 1) {
    optimalEl.textContent = String(optimalGear);
    const delta = currentGear - optimalGear;
    if (delta === 0) {
      deltaEl.textContent = " ✓ matches current";
    } else if (delta > 0) {
      deltaEl.textContent = ` (over-geared by ${delta})`;
    } else {
      deltaEl.textContent = ` (under-geared by ${-delta})`;
    }
  } else {
    optimalEl.textContent = "—";
    deltaEl.textContent = "";
  }
  setBar("barAccel", "accelText", s.accel);
  setBar("barBrake", "brakeText", s.brake);
  setBar("barClutch", "clutchText", s.clutch);
  drawRpmGauge(s.rpm || 0, s.max_rpm || 0, s.peak_power_rpm_est || 0);
  // packet rate
  if (telemetryStatus) {
    document.getElementById("liveRate").textContent =
      `${telemetryStatus.packets_unique} ticks · ${telemetryStatus.subscriber_count} sub`;
  }
}

function setBar(barId, textId, raw) {
  const v = Math.max(0, Math.min(255, raw || 0));
  document.getElementById(barId).style.width = `${(v / 255) * 100}%`;
  document.getElementById(textId).textContent = v;
}

function formatGear(g) {
  if (g == null) return "—";
  if (g === 0) return "R";
  if (g === 11) return "*";
  return String(g);
}

function drawRpmGauge(rpm, maxRpm, peakPowerRpm) {
  const svg = document.getElementById("rpmGauge");
  if (!svg) return;
  const cx = 110, cy = 110, r = 86;
  // Half-circle from -180° to 0° (left to right)
  const startA = -Math.PI, endA = 0;
  const frac = maxRpm > 0 ? Math.min(1, rpm / maxRpm) : 0;
  const angle = startA + (endA - startA) * frac;

  const arc = (a1, a2, color, width) => {
    const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
    const x2 = cx + r * Math.cos(a2), y2 = cy + r * Math.sin(a2);
    const large = (a2 - a1) > Math.PI ? 1 : 0;
    return `<path d="M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2}" stroke="${color}" stroke-width="${width}" fill="none" stroke-linecap="round" />`;
  };
  const redlineFrac = 0.90;
  const redlineA = startA + (endA - startA) * redlineFrac;
  const powerBandStart = peakPowerRpm > 0 && maxRpm > 0
    ? startA + (endA - startA) * Math.max(0, (peakPowerRpm * 0.85) / maxRpm)
    : null;
  const powerBandEnd = peakPowerRpm > 0 && maxRpm > 0
    ? startA + (endA - startA) * Math.min(1, peakPowerRpm / maxRpm)
    : null;

  let html = arc(startA, endA, "#2c333d", 10);
  if (powerBandStart !== null && powerBandEnd !== null) {
    html += arc(powerBandStart, powerBandEnd, "rgba(110, 196, 122, 0.30)", 10);
  }
  html += arc(redlineA, endA, "rgba(225, 97, 97, 0.45)", 10);
  if (frac > 0) {
    html += arc(startA, angle, frac > redlineFrac ? "#e16161" : "#d4a056", 10);
  }
  // Needle
  const nx = cx + (r - 14) * Math.cos(angle), ny = cy + (r - 14) * Math.sin(angle);
  html += `<line x1="${cx}" y1="${cy}" x2="${nx}" y2="${ny}" stroke="#e5e7eb" stroke-width="2" />`;
  html += `<circle cx="${cx}" cy="${cy}" r="3" fill="#e5e7eb" />`;
  svg.innerHTML = html;
}

// ---------------------------------------------------------------------------
// Charts (uPlot lazy)
// ---------------------------------------------------------------------------

let lossChart = null, torqueChart = null, alphaChart = null;

function ensureLossChart() {
  if (lossChart || !window.uPlot) return;
  const opts = {
    width: document.getElementById("lossChart").clientWidth,
    height: 220,
    cursor: { drag: { x: false, y: false } },
    legend: { show: false },
    axes: [
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, ticks: { stroke: "#2c333d" } },
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, ticks: { stroke: "#2c333d" } },
      { side: 1, stroke: "#5e6470", grid: { show: false }, ticks: { stroke: "#2c333d" } },
    ],
    scales: { x: { time: false }, y: { auto: true }, alpha: { auto: false, range: [0, 1.05] } },
    series: [
      {},
      { label: "loss", stroke: "#d4a056", width: 1.5, scale: "y" },
      { label: "α heur", stroke: "#6a9dd1", width: 1, scale: "alpha", dash: [4, 3] },
    ],
  };
  lossChart = new window.uPlot(opts, [[], [], []], document.getElementById("lossChart"));
}

function updateLossChart(records) {
  if (!records || !records.length) return;
  // Build series from records
  state.trainingSeries.t = records.map((_, i) => i);
  state.trainingSeries.loss = records.map((r) => r.loss);
  state.trainingSeries.alpha = records.map((r) => r.alpha_heuristic);
  ensureLossChart();
  if (lossChart) {
    lossChart.setData([state.trainingSeries.t, state.trainingSeries.loss, state.trainingSeries.alpha]);
  }
}

function ensureTorqueChart() {
  if (torqueChart || !window.uPlot) return;
  const opts = {
    width: document.getElementById("torqueChart").clientWidth,
    height: 220,
    cursor: { drag: { x: false, y: false } },
    legend: { show: false },
    scales: { x: { auto: true }, y: { auto: true } },
    axes: [
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, label: "RPM" },
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, label: "Torque (Nm)" },
    ],
    series: [
      {},
      { label: "samples", stroke: "rgba(212, 160, 86, 0.55)", points: { show: true, size: 2, stroke: "rgba(212, 160, 86, 0.55)", fill: "rgba(212, 160, 86, 0.55)" }, paths: () => null },
      { label: "curve", stroke: "#e5e7eb", width: 2 },
    ],
  };
  torqueChart = new window.uPlot(opts, [[], [], []], document.getElementById("torqueChart"));
}

function updateTorqueChart(data) {
  ensureTorqueChart();
  if (!torqueChart) return;
  const scatter = data.scatter || [];
  const curve = data.curve || [];
  // Combine into shared x-axis: scatter rpms then curve rpms.
  const xs = [...scatter.map((p) => p[0]), ...curve.map((p) => p[0])];
  // For two y series with different x, uPlot wants matching arrays. We use
  // null for missing values in each series at each x position.
  const ord = xs.map((_, i) => i);
  const ys1 = [...scatter.map((p) => p[1]), ...curve.map(() => null)];
  const ys2 = [...scatter.map(() => null), ...curve.map((p) => p[1])];
  torqueChart.setData([ord, ys1, ys2]);
  document.getElementById("tcSamples").textContent = data.sample_count;
  document.getElementById("tcPeak").textContent = data.peak_rpm ? Math.round(data.peak_rpm) : "—";
}

function ensureAlphaChart() {
  if (alphaChart || !window.uPlot) return;
  const opts = {
    width: document.getElementById("alphaChart").clientWidth,
    height: 140,
    cursor: { drag: { x: false, y: false } },
    legend: { show: false },
    scales: { x: { auto: true }, y: { range: [0, 1.05] } },
    axes: [
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, label: "user shifts" },
      { stroke: "#5e6470", grid: { stroke: "#1d2127" } },
    ],
    series: [
      {},
      { label: "α heur", stroke: "#6a9dd1", width: 1.5 },
      { label: "current", stroke: "#d4a056", width: 0, points: { show: true, size: 6, stroke: "#d4a056", fill: "#d4a056" } },
    ],
  };
  alphaChart = new window.uPlot(opts, [[], [], []], document.getElementById("alphaChart"));
}

function updateAlphaChart(curve) {
  ensureAlphaChart();
  if (!alphaChart) return;
  // Compose two series: full curve + a single dot at current_x/current_y
  const xs = curve.xs;
  const ys = curve.ys;
  const xsAug = [...xs, curve.current_x];
  const ysCurve = [...ys, null];
  const ysDot = xs.map(() => null);
  ysDot.push(curve.current_y);
  alphaChart.setData([xsAug, ysCurve, ysDot]);
  document.getElementById("alphaPos").textContent =
    `${curve.current_x} shifts · α = ${curve.current_y.toFixed(3)}`;
}

// ---------------------------------------------------------------------------
// Render: training meta + losses
// ---------------------------------------------------------------------------

function renderTraining(trainStatus, metricsRecords) {
  const s = trainStatus || {};
  const setText = (id, v) => { document.getElementById(id).textContent = v ?? "—"; };
  setText("metLoss", s.last_loss != null && !isNaN(s.last_loss) ? s.last_loss.toFixed(3) : "—");
  setText("metAcc", s.last_acc != null && !isNaN(s.last_acc) ? s.last_acc.toFixed(3) : "—");
  setText("metAlpha", s.alpha_heuristic != null ? s.alpha_heuristic.toFixed(3) : "—");
  setText("metBuffer", s.global_buffer_size);
  setText("metSteps", s.total_steps);
  setText("metShifts", s.total_user_shifts);
  // L3 instrumentation. The fraction is the actionable number:
  //   <5%  -> gate not earning its keep
  //   >50% -> threshold too strict
  const prop = s.heuristic_upshifts_proposed || 0;
  const gated = s.heuristic_upshifts_gated_by_landing || 0;
  const frac = prop ? (gated / prop) : 0;
  setText("metV7UpProp", prop.toLocaleString());
  setText("metV7UpGated", prop ? `${gated.toLocaleString()} (${(frac * 100).toFixed(1)}%)` : "—");
  setText("metUserLabels", s.use_user_labels === false ? "disabled" : "enabled");
  // EWC state. Three observable conditions:
  //   anchor + fisher both loaded -> penalty active
  //   anchor loaded, fisher missing -> "warming" (Fisher built lazily
  //     once global_buf reaches fisher_samples)
  //   neither -> "—" (EWC disabled or cold start with no warm-start
  //     checkpoint to anchor against)
  const ewcEnabled = !!s.ewc_enabled;
  const anchorLoaded = !!s.ewc_anchor_loaded;
  const fisherLoaded = !!s.ewc_fisher_loaded;
  setText("metEwcAnchor", ewcEnabled
    ? (anchorLoaded ? "loaded" : "—")
    : "disabled");
  setText("metEwcFisher", ewcEnabled
    ? (fisherLoaded ? "loaded" : (anchorLoaded ? "warming" : "—"))
    : "disabled");
  const ce = s.last_loss_ce;
  const ewc = s.last_loss_ewc;
  setText("metLossCeEwc",
    (ce != null && !isNaN(ce)) || (ewc != null && !isNaN(ewc))
      ? `${(ce != null && !isNaN(ce)) ? ce.toFixed(3) : "—"} / ${(ewc != null && !isNaN(ewc)) ? ewc.toFixed(3) : "—"}`
      : "—");
  document.getElementById("trainingMeta").textContent =
    s.checkpoint_age_s != null ? `ckpt ${Math.round(s.checkpoint_age_s)}s ago` : "";
  if (metricsRecords) updateLossChart(metricsRecords);
}

// ---------------------------------------------------------------------------
// Render: cars + selection
// ---------------------------------------------------------------------------

function renderCars(cars) {
  // Cache the cars array so other panels (renderCurrentCar) can
  // read the per-car LoRA norm without a second API call.
  state.cars = cars;
  const tbody = document.querySelector("#carsTable tbody");
  // tbody.innerHTML = "" removes the previous <tr>s; their `click`
  // listeners are unreachable and GC'd. Static listeners (pill clicks,
  // settings buttons, the select's `change`) live on elements that we
  // never re-create, so they don't accumulate. Don't change this pattern
  // without auditing for listener leaks across a long session.
  tbody.innerHTML = "";
  for (const c of cars) {
    const tr = document.createElement("tr");
    if (state.selectedCar === c.car_ordinal) tr.classList.add("selected");
    const name = (c.name) || (state.carNames && state.carNames[c.car_ordinal]) || "";
    const lastSeen = c.seconds_since_seen != null ? `${c.seconds_since_seen}s` : "—";
    // Peak-power RPM cell. >0 once binned-median estimator has enough
    // samples; "—" on cold start makes the difference visible.
    const peakPower = c.peak_power_rpm && c.peak_power_rpm > 0
      ? `${Math.round(c.peak_power_rpm)}` : "—";
    // LoRA cell. A simple two-state badge ("specialized" / "—") plus
    // the numeric norm so the row's movement is visible.
    let loraCell = "—";
    if (c.has_lora_head) {
      loraCell = `<span class="gear-tag override" title="LoRA-head specialization norm">specialized · ${c.lora_row_norm.toFixed(3)}</span>`;
    } else if (c.lora_row_norm != null && c.lora_row_norm > 0) {
      loraCell = `<span class="muted" title="LoRA-head specialization norm">${c.lora_row_norm.toFixed(3)}</span>`;
    }

    // Gear cell: render the three documented states.
    const tdGear = document.createElement("td");
    tdGear.appendChild(buildGearCell(c));

    tr.innerHTML = `
      <td>${c.car_ordinal}</td>
      <td>${escapeHtml(name)}</td>
      <td class="gear-slot"></td>
      <td>${c.minutes_estimate.toFixed(1)}</td>
      <td>${c.max_rpm || "—"}</td>
      <td>${peakPower}</td>
      <td>${loraCell}</td>
      <td>${lastSeen}</td>
    `;
    // Replace the placeholder gear cell with the constructed one. We
    // can't put the rich content directly in the innerHTML template
    // because the action buttons need real listeners.
    const slot = tr.querySelector(".gear-slot");
    slot.replaceWith(tdGear);
    tr.addEventListener("click", (e) => {
      // Don't switch selection when clicking the per-cell actions.
      if (e.target.closest(".gear-action")) return;
      selectCar(c.car_ordinal);
    });
    tbody.appendChild(tr);
  }
  // After the table is rendered, surface any auto>override prompts.
  maybePromptPromotions(cars);
  // Update torque-car selector
  const sel = document.getElementById("torqueCarSel");
  const prev = sel.value;
  sel.innerHTML = "";
  for (const c of cars) {
    const o = document.createElement("option");
    o.value = c.car_ordinal;
    o.textContent = `${c.car_ordinal} · ${(state.carNames && state.carNames[c.car_ordinal]) || "—"}`;
    sel.appendChild(o);
  }
  if (prev) sel.value = prev;
  if (!sel.value && cars.length) sel.value = cars[0].car_ordinal;
  if (!state.selectedCar && sel.value) selectCar(parseInt(sel.value, 10));
}

async function selectCar(ord) {
  state.selectedCar = ord;
  for (const tr of document.querySelectorAll("#carsTable tbody tr")) {
    tr.classList.toggle("selected", parseInt(tr.firstElementChild.textContent, 10) === ord);
  }
  document.getElementById("torqueCarSel").value = ord;
  try {
    const data = await API.get(`/api/cars/${ord}/torque_curve`);
    updateTorqueChart(data);
  } catch (e) {
    /* ignore */
  }
}

// ---------------------------------------------------------------------------
// Render: decisions table
// ---------------------------------------------------------------------------

function renderDecisions(rows) {
  const tbody = document.querySelector("#decisionsTable tbody");
  // Listener-leak invariant (same as renderCars): innerHTML="" removes
  // the old <tr>s; any listeners attached to them are GC'd. Do not move
  // a wire-up into this function; static listeners (none for decisions,
  // currently) must stay outside the render path.
  tbody.innerHTML = "";
  const last = rows.slice(-40).reverse();
  for (const d of last) {
    const tr = document.createElement("tr");
    const cls = ["action-hold", "action-up", "action-down"][d.action] || "";
    const actName = ["HOLD", "UP", "DOWN"][d.action] || "?";
    const t = new Date((d.t || 0) * 1000).toLocaleTimeString();
    tr.innerHTML = `
      <td>${t}</td>
      <td>${d.car_ordinal}</td>
      <td>${formatGear(d.gear)}</td>
      <td>${Math.round(d.rpm)}</td>
      <td class="${cls}">${actName}</td>
      <td>${d.confidence != null ? d.confidence.toFixed(2) : "—"}</td>
      <td>${d.mode === 1 ? "A" : "O"}</td>
    `;
    tbody.appendChild(tr);
  }
  document.getElementById("decisionsMeta").textContent = `${rows.length} recent`;
}

// ---------------------------------------------------------------------------
// Render: model vs heuristic
// ---------------------------------------------------------------------------

function renderModelV7(data) {
  const tbody = document.querySelector("#modelV7Table tbody");
  // Listener-leak invariant (same as renderCars): innerHTML="" removes
  // the old rows and their listeners; do not wire listeners inside this
  // render. Currently this table is non-interactive -- keep it that way
  // or move the wire-up to a one-shot init.
  tbody.innerHTML = "";
  for (const row of data.cars || []) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.car_ordinal}</td>
      <td>${row.p25.toFixed(2)}</td>
      <td>${row.p50.toFixed(2)}</td>
      <td>${row.p75.toFixed(2)}</td>
      <td>${row.count}</td>
    `;
    tbody.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------
// Render: embeddings
// ---------------------------------------------------------------------------

function renderEmbeddings(data) {
  const status = document.getElementById("embedStatus");
  if (!data.ready) {
    status.textContent = data.reason || "not ready";
    document.getElementById("embedDeltas").innerHTML = "";
    document.getElementById("embedNeighbors").innerHTML = "";
    return;
  }
  status.textContent = "";
  // Listener-leak invariant (same as renderCars): innerHTML="" on the
  // two <ol>s clears their <li>s; if you add per-item click handlers
  // later, ensure the previous batch is gone before re-wiring.
  const deltas = document.getElementById("embedDeltas");
  deltas.innerHTML = "";
  for (const r of (data.rows || []).slice(0, 12)) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${r.car_ordinal}</span><span>${r.delta_from_mean.toFixed(3)}</span>`;
    deltas.appendChild(li);
  }
  const nbrs = document.getElementById("embedNeighbors");
  nbrs.innerHTML = "";
  for (const r of (data.neighbors || []).slice(0, 12)) {
    const li = document.createElement("li");
    const ns = r.neighbors.map((n) => `${n.car_ordinal}:${n.cos.toFixed(2)}`).join(" ");
    li.innerHTML = `<span>${r.car_ordinal}</span><span>${ns || "—"}</span>`;
    nbrs.appendChild(li);
  }
}

// ---------------------------------------------------------------------------
// WebSocket: status stream
// ---------------------------------------------------------------------------

function connectStatusWS() {
  const url = `ws://${location.host}/ws/status`;
  const ws = new WebSocket(url);
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (e) { return; }
    if (msg.kind === "status") {
      applyStatus(msg.snapshot);
    } else if (msg.kind === "process") {
      // single-process update -- patch the cached list and re-render via rAF
      state.processes = state.processes.map((p) =>
        (p.name === msg.snapshot.name ? msg.snapshot : p));
      markDirty("pills");
    }
  };
  ws.onclose = () => { setTimeout(connectStatusWS, 1000); };
  ws.onerror = () => { try { ws.close(); } catch (e) {} };
}

// Register panel renderers. They read from `state` synchronously so the
// flush always paints the latest snapshot, never a stale closure.
PANELS.pills = () => renderPills(state.processes);
PANELS.mode = () => renderMode(state.infer);
PANELS.currentCar = () => renderCurrentCar(state.infer);
PANELS.live = () => renderLive(state.infer, state.telemetry);

function applyStatus(snap) {
  // Synchronous state mutation; rendering is deferred to next animation
  // frame. Latest snapshot always wins because we read from state in the
  // flush, not from captured closures here.
  state.telemetry = snap.telemetry;
  state.infer = snap.infer;
  state.train = snap.train;
  if (snap.processes) state.processes = snap.processes;
  markDirty("pills", "mode", "currentCar", "live");
}

// ---------------------------------------------------------------------------
// WebSocket: log stream
// ---------------------------------------------------------------------------

let activeLogWS = null;
function switchLogTab(name) {
  state.activeLogTab = name;
  for (const t of document.querySelectorAll(".log-tab")) {
    t.classList.toggle("active", t.dataset.name === name);
  }
  document.getElementById("logPanel").textContent = "";
  if (activeLogWS) { try { activeLogWS.close(); } catch (e) {} }
  const url = `ws://${location.host}/ws/logs/${name}`;
  const ws = new WebSocket(url);
  activeLogWS = ws;
  ws.onmessage = (ev) => {
    let line;
    try { line = JSON.parse(ev.data); } catch (e) { return; }
    appendLogLine(line);
  };
  ws.onclose = () => { /* user may switch tabs */ };
}

// Log lines arrive in bursts (stderr stack traces, training-step prints).
// Buffer + flush once per frame to avoid one reflow per line.
// Cap at the same 1000 we cap the DOM at: a 5k-line burst should never
// materialize as 5k DOM nodes even momentarily. Trim at *append* time,
// not flush time, so the buffer itself never holds more than the cap.
const _LOG_BUFFER_CAP = 1000;
const _logBuffer = [];
let _logRaf = 0;
function appendLogLine(line) {
  if (!line || !line.text) return;
  _logBuffer.push(line);
  if (_logBuffer.length > _LOG_BUFFER_CAP) {
    _logBuffer.splice(0, _logBuffer.length - _LOG_BUFFER_CAP);
  }
  if (_logRaf) return;
  _logRaf = requestAnimationFrame(flushLogLines);
}
function flushLogLines() {
  _logRaf = 0;
  if (_logBuffer.length === 0) return;
  const filter = state.logFilter.toLowerCase();
  const pane = document.getElementById("logPanel");
  if (!pane) { _logBuffer.length = 0; return; }
  const frag = document.createDocumentFragment();
  for (const line of _logBuffer) {
    if (filter && !line.text.toLowerCase().includes(filter)) continue;
    const span = document.createElement("span");
    if (line.stream === "stderr") span.className = "stderr";
    else if (line.stream === "system") span.className = "system";
    span.textContent = line.text + "\n";
    frag.appendChild(span);
  }
  _logBuffer.length = 0;
  pane.appendChild(frag);
  // Cap at 1000 lines. Element removal also drops any attached
  // listeners via GC -- not relevant here since log spans have none.
  while (pane.childElementCount > 1000) pane.removeChild(pane.firstChild);
  pane.scrollTop = pane.scrollHeight;
}

// ---------------------------------------------------------------------------
// Pill popover (per-process menu)
// ---------------------------------------------------------------------------

let pillMenuFor = null;
function openPillMenu(name, anchor) {
  pillMenuFor = name;
  const proc = state.processes.find((p) => p.name === name);
  const m = document.getElementById("pillMenu");
  document.getElementById("pmTitle").textContent = proc ? proc.label : name;
  document.getElementById("pmPolicy").value = proc ? proc.restart_policy : "manual";
  document.getElementById("pmDetails").textContent =
    proc ? `pid ${proc.pid || "—"} · ${proc.state}${proc.exit_reason ? " · " + proc.exit_reason : ""}` : "";
  const rect = anchor.getBoundingClientRect();
  m.style.top = `${rect.bottom + 6}px`;
  m.style.left = `${rect.left}px`;
  m.hidden = false;
}
function closePillMenu() {
  pillMenuFor = null;
  document.getElementById("pillMenu").hidden = true;
}

// ---------------------------------------------------------------------------
// Settings drawer
// ---------------------------------------------------------------------------

let settingsCurrentFile = "runtime";
async function openSettings() {
  document.getElementById("settingsDrawer").hidden = false;
  // Reserve grid space for the drawer (see body.drawer-open in app.css)
  // so its 520px never sits on top of the right-hand cards.
  document.body.classList.add("drawer-open");
  // Trigger uPlot resize after the layout settles -- the cards shrunk.
  setTimeout(resizeAllCharts, 220);
  await loadSettingsFile(settingsCurrentFile);
}
function closeSettings() {
  document.getElementById("settingsDrawer").hidden = true;
  document.body.classList.remove("drawer-open");
  setTimeout(resizeAllCharts, 220);
}

function resizeAllCharts() {
  // uPlot doesn't watch its container; tell each chart to re-measure.
  for (const c of [lossChart, torqueChart, alphaChart, rlRewardChart, rlLossChart]) {
    if (!c) continue;
    const w = c.root.parentElement?.clientWidth;
    if (w && w > 0) {
      try { c.setSize({ width: w, height: c.height }); } catch (e) {}
    }
  }
}
async function loadSettingsFile(name) {
  settingsCurrentFile = name;
  for (const t of document.querySelectorAll(".settings-tab")) {
    t.classList.toggle("active", t.dataset.file === name);
  }
  document.getElementById("settingsStatus").textContent = "loading…";
  try {
    const data = await API.get(`/api/config/${name}`);
    document.getElementById("settingsEditor").value = JSON.stringify(data, null, 2);
    document.getElementById("settingsStatus").textContent = "loaded";
  } catch (e) {
    document.getElementById("settingsStatus").textContent = `error: ${e.message}`;
  }
}
async function saveSettingsFile() {
  document.getElementById("settingsStatus").textContent = "validating…";
  let parsed;
  try {
    parsed = JSON.parse(document.getElementById("settingsEditor").value);
  } catch (e) {
    document.getElementById("settingsStatus").textContent = `invalid JSON: ${e.message}`;
    return;
  }
  try {
    await API.put(`/api/config/${settingsCurrentFile}`, parsed);
    document.getElementById("settingsStatus").textContent = "saved — restart affected process to apply";
    toast("Config saved. Restart the process to apply.", "ok");
  } catch (e) {
    document.getElementById("settingsStatus").textContent = `error: ${e.message}`;
    toast(`Save failed: ${e.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// Initial polling fetches (heavier endpoints, every few seconds)
// ---------------------------------------------------------------------------

async function pollHeavy() {
  try {
    const [processes, statusSnap, metrics, decisions, cars, alpha, modelV7, embeds, ckpt, carCfg, rlMetrics, rlDisagree, rlStatus, rlRewardTrend, rlLossTrend, rlPerCar] = await Promise.all([
      // /api/processes + /api/status keep the top-bar pills + live
      // telemetry alive even when the WebSocket isn't connected (e.g.
      // websockets lib missing on the server, or browser cache).
      API.get("/api/processes").catch(() => []),
      API.get("/api/status").catch(() => null),
      API.get("/api/metrics/training?limit=400"),
      API.get("/api/metrics/decisions?limit=200"),
      API.get("/api/cars"),
      API.get("/api/alpha_curve"),
      API.get("/api/model_vs_heuristic"),
      API.get("/api/checkpoint/embeddings").catch(() => ({ ready: false, reason: "fetch error" })),
      API.get("/api/checkpoint").catch(() => ({})),
      API.get("/api/config/cars").catch(() => ({})),
      API.get("/api/metrics/rl").catch(() => ({ events: [], component_means: {}, n_pseudo: 0 })),
      API.get("/api/rl/disagreement").catch(() => []),
      API.get("/api/rl/status").catch(() => ({ enabled: false, mode: "observing" })),
      API.get("/api/metrics/rl_reward_trend?window=200&smooth=20").catch(() => ({ reward: [], rolling: [] })),
      API.get("/api/metrics/rl_loss_trend?limit=500").catch(() => ({ step: [] })),
      API.get("/api/metrics/rl_per_car?window=500").catch(() => []),
    ]);
    state.rlStatus = rlStatus;
    renderRLToggleButton();
    if (processes && processes.length) {
      state.processes = processes;
      markDirty("pills");
    }
    if (statusSnap) {
      // Reuse the exact same path the WS uses so the live panel,
      // current-car card, and mode indicator all update.
      applyStatus(statusSnap);
    }
    state.carNames = {};
    for (const [k, v] of Object.entries(carCfg || {})) {
      if (k.startsWith("_")) continue;
      state.carNames[parseInt(k, 10)] = v.name || "";
    }
    renderTraining(state.train, metrics);
    renderDecisions(decisions);
    renderCars(cars);
    updateAlphaChart(alpha);
    renderModelV7(modelV7);
    renderEmbeddings(embeds);
    renderRLPanel(state.train, rlMetrics, rlDisagree, rlRewardTrend, rlLossTrend, rlPerCar);
  } catch (e) {
    /* ignore -- next tick will retry */
  }
}

// ---------------------------------------------------------------------------
// Wire up controls
// ---------------------------------------------------------------------------

function wireControls() {
  // pill clicks open the menu
  for (const pill of document.querySelectorAll(".pill")) {
    pill.addEventListener("click", (e) => openPillMenu(pill.dataset.name, pill));
  }
  document.addEventListener("click", (e) => {
    const m = document.getElementById("pillMenu");
    if (m.hidden) return;
    if (!m.contains(e.target) && !e.target.closest(".pill")) closePillMenu();
  });
  document.querySelectorAll("#pillMenu [data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!pillMenuFor) return;
      const action = btn.dataset.action;
      try {
        await API.post(`/api/processes/${pillMenuFor}/${action}`);
        toast(`${pillMenuFor}: ${action} ok`, "ok");
      } catch (e) {
        toast(`${pillMenuFor}: ${action} failed`, "error");
      }
      closePillMenu();
    });
  });
  document.getElementById("pmPolicy").addEventListener("change", async (e) => {
    if (!pillMenuFor) return;
    try {
      await API.post(`/api/processes/${pillMenuFor}/restart_policy`, { policy: e.target.value });
    } catch (err) {
      toast("policy update failed", "error");
    }
  });

  document.getElementById("startAllBtn").addEventListener("click", async () => {
    await API.post("/api/processes/start_all"); toast("starting all", "ok");
  });
  document.getElementById("stopAllBtn").addEventListener("click", async () => {
    await API.post("/api/processes/stop_all"); toast("stopping all", "ok");
  });
  document.getElementById("emergencyBtn").addEventListener("click", async () => {
    try { await API.post("/api/emergency_stop"); toast("emergency stop sent", "ok"); }
    catch (e) { toast("emergency stop failed", "error"); }
  });

  document.getElementById("settingsBtn").addEventListener("click", openSettings);
  document.getElementById("closeSettingsBtn").addEventListener("click", closeSettings);
  document.querySelectorAll(".settings-tab").forEach((t) => {
    t.addEventListener("click", () => loadSettingsFile(t.dataset.file));
  });
  document.getElementById("settingsSaveBtn").addEventListener("click", saveSettingsFile);
  document.getElementById("settingsReloadBtn").addEventListener("click", () => loadSettingsFile(settingsCurrentFile));

  document.querySelectorAll(".log-tab").forEach((t) => {
    t.addEventListener("click", () => switchLogTab(t.dataset.name));
  });
  document.getElementById("logFilter").addEventListener("input", (e) => {
    state.logFilter = e.target.value;
  });

  document.getElementById("torqueCarSel").addEventListener("change", (e) => {
    selectCar(parseInt(e.target.value, 10));
  });
  document.getElementById("refreshCarsBtn").addEventListener("click", pollHeavy);

  // global hotkey: Ctrl+Shift+F12 in-page also triggers the same endpoint
  // (the Windows global hotkey is what works when game has focus; this is
  // the in-page fallback).
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey && e.shiftKey && e.key === "F12") {
      e.preventDefault();
      API.post("/api/emergency_stop").then(() => toast("emergency stop", "ok"));
    }
  });

  // RL engage / disengage buttons in the mode pill area
  document.getElementById("rlEngageBtn").addEventListener("click", async () => {
    try { await API.post("/api/rl/engage"); toast("RL: DRIVING", "ok"); }
    catch (e) { toast(`Engage failed: ${e.message}`, "error"); }
  });
  document.getElementById("rlDisengageBtn").addEventListener("click", async () => {
    try { await API.post("/api/rl/disengage"); toast("RL: PROPOSING", "ok"); }
    catch (e) { toast(`Disengage failed: ${e.message}`, "error"); }
  });

  // Calibrate rev-limit: 10-second countdown so the user can alt-tab back
  // to the game, then the bot presses clutch + accel for ~3 s. Telemetry
  // observes the clamped RPM and per_car_state records it as the verified
  // rev limit for the current car.
  document.getElementById("calibrateRevBtn").addEventListener("click", async () => {
    if (!confirm(
      "Rev-limit calibration:\n\n" +
      " - Alt-tab to the game NOW.\n" +
      " - Be stationary in a SAFE place (in race or free-roam at rest).\n" +
      " - In 10 seconds the bot will press CLUTCH + ACCEL for 3 s.\n\n" +
      "Continue?")) return;
    const btn = document.getElementById("calibrateRevBtn");
    const origText = btn.textContent;
    btn.disabled = true;
    try {
      for (let i = 10; i >= 1; i--) {
        btn.textContent = `Calibrating in ${i}…`;
        await new Promise((res) => setTimeout(res, 1000));
      }
      btn.textContent = "Pressing keys…";
      const r = await API.post("/api/calibrate/rev_limit", { duration_s: 3.0 });
      const verifiedCount = (r.verified || []).length;
      if (verifiedCount > 0) {
        const v = r.verified[r.verified.length - 1];
        toast(`Rev limit calibrated: ${Math.round(v.rev_limit_rpm)} RPM (car ${v.car_ordinal}). Starting training + inference…`, "ok");
        // Auto-start the training + inference routine. Telemetry is
        // expected to already be running (otherwise the calibration
        // couldn't have observed the limiter).
        try { await API.post("/api/processes/start_all"); } catch (e) {}
      } else {
        toast(`Calibration ran (${r.duration_s}s) but no verified value — is the game window focused? Telemetry running? Not autostarting training.`, "error");
      }
      pollHeavy();
    } catch (e) {
      toast(`Calibration failed: ${e.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  });

  // Top-bar Enable / Disable RL toggle.
  document.getElementById("rlToggleBtn").addEventListener("click", async () => {
    const enabled = state.rlStatus ? state.rlStatus.enabled : false;
    const next = !enabled;
    const action = next ? "Enable" : "Disable";
    if (!confirm(`${action} online RL? This will write runtime.json and restart the training process.`)) return;
    try {
      const res = await API.post("/api/rl/enabled", { enabled: next, restart_training: true });
      toast(`RL ${next ? "ENABLED" : "DISABLED"}${res.restarted_training ? " (training restarting)" : ""}`, "ok");
      // refresh status immediately so the button label updates without
      // waiting for the next pollHeavy round
      pollRLStatus();
      pollHeavy();
    } catch (e) {
      toast(`RL toggle failed: ${e.message}`, "error");
    }
  });
}

// ---------------------------------------------------------------------------
// RL section rendering
// ---------------------------------------------------------------------------

function isFiniteNum(v) { return typeof v === "number" && isFinite(v); }

// Top-bar toggle reflects /api/rl/status. Polled at the heavy interval.
async function pollRLStatus() {
  try {
    const s = await API.get("/api/rl/status");
    state.rlStatus = s;
    renderRLToggleButton();
  } catch (e) { /* ignore */ }
}

function renderRLToggleButton() {
  const btn = document.getElementById("rlToggleBtn");
  if (!btn) return;
  const s = state.rlStatus;
  if (!s) {
    btn.textContent = "RL: —";
    btn.dataset.state = "";
    return;
  }
  btn.textContent = s.enabled ? "RL: ON" : "RL: off";
  btn.dataset.state = s.enabled ? "on" : "off";
  btn.title = s.enabled
    ? `RL is ENABLED. Mode: ${s.mode}. Click to disable + restart training.`
    : `RL is DISABLED (supervised BC). Click to enable + restart training.`;
}

let rlRewardChart = null, rlLossChart = null;

function ensureRLRewardChart() {
  if (rlRewardChart || !window.uPlot) return;
  const container = document.getElementById("rlRewardChart");
  if (!container) return;
  const opts = {
    width: container.clientWidth || 400,
    height: 160,
    cursor: { drag: { x: false, y: false } },
    legend: { show: false },
    axes: [
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, ticks: { stroke: "#2c333d" } },
      { stroke: "#5e6470", grid: { stroke: "#1d2127" } },
    ],
    scales: { x: { time: false }, y: { auto: true } },
    series: [
      {},
      { label: "reward", stroke: "rgba(180,180,180,0.35)", width: 1, points: { show: true, size: 2, stroke: "rgba(180,180,180,0.6)", fill: "rgba(180,180,180,0.6)" }, paths: () => null },
      { label: "rolling", stroke: "#d4a056", width: 2 },
    ],
  };
  rlRewardChart = new window.uPlot(opts, [[], [], []], container);
}

function updateRLRewardChart(trend) {
  ensureRLRewardChart();
  if (!rlRewardChart || !trend || !trend.reward || !trend.reward.length) return;
  const xs = trend.reward.map((_, i) => i);
  const raw = trend.reward;
  const rolling = trend.rolling;
  try { rlRewardChart.setData([xs, raw, rolling]); } catch (e) {}
}

function ensureRLLossChart() {
  if (rlLossChart || !window.uPlot) return;
  const container = document.getElementById("rlLossChart");
  if (!container) return;
  const opts = {
    width: container.clientWidth || 400,
    height: 160,
    cursor: { drag: { x: false, y: false } },
    legend: { show: false },
    axes: [
      { stroke: "#5e6470", grid: { stroke: "#1d2127" }, ticks: { stroke: "#2c333d" } },
      { stroke: "#5e6470", grid: { stroke: "#1d2127" } },
    ],
    scales: { x: { time: false }, y: { auto: true } },
    series: [
      {},
      { label: "TD",    stroke: "#d4a056", width: 1.5 },
      { label: "BC-KL", stroke: "#6a9dd1", width: 1, dash: [4, 3] },
      { label: "EWC",   stroke: "#6ec47a", width: 1, dash: [2, 3] },
    ],
  };
  rlLossChart = new window.uPlot(opts, [[], [], [], []], container);
}

function updateRLLossChart(trend) {
  ensureRLLossChart();
  if (!rlLossChart || !trend || !trend.step || !trend.step.length) return;
  try {
    rlLossChart.setData([
      trend.step, trend.loss_td, trend.loss_bc_kl, trend.loss_ewc,
    ]);
  } catch (e) {}
}

// Display name overrides for very long component keys. Anything not
// listed renders verbatim.
const REWARD_COMPONENT_LABELS = {
  "downshift_acceleration_gain": "downshift_accel_gain",
  "upshift_rpm_proximity": "upshift_rpm_prox",
  "gear_match_bonus": "gear_match",
  "wrong_gear_hold": "wrong_gear_hold",
};

function renderRewardDecomp(elId, components, totalLabel) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.innerHTML = "";
  if (!components || !Object.keys(components).length) return;
  const max = Math.max(0.01, ...Object.values(components).map((v) => Math.abs(v)));
  for (const [name, v] of Object.entries(components)) {
    const row = document.createElement("div");
    row.className = "decomp-row " + (v >= 0 ? "pos" : "neg");
    const label = document.createElement("span");
    label.className = "decomp-name";
    label.textContent = REWARD_COMPONENT_LABELS[name] || name;
    const bar = document.createElement("div");
    bar.className = "decomp-bar";
    const fill = document.createElement("div");
    fill.className = "decomp-fill";
    fill.style.width = `${(Math.abs(v) / max) * 100}%`;
    bar.appendChild(fill);
    const val = document.createElement("span");
    val.className = "decomp-val";
    val.textContent = v.toFixed(3);
    row.append(label, bar, val);
    el.appendChild(row);
  }
  if (totalLabel != null) {
    const total = Object.values(components).reduce((a, b) => a + b, 0);
    const totalRow = document.createElement("div");
    totalRow.className = "decomp-row total";
    totalRow.innerHTML = `<span class="decomp-name">${totalLabel}</span><span class="decomp-val">${total.toFixed(3)}</span>`;
    el.appendChild(totalRow);
  }
}

function renderRLPanel(trainStatus, rlMetrics, disagreement, rewardTrend, lossTrend, perCar) {
  const card = document.getElementById("cardRL");
  // Show the card if EITHER training is reporting RL state, OR runtime
  // config has rl.enabled=true (so the user sees the panel right after
  // enabling, before the training process boots).
  const trainRl = !!(trainStatus && trainStatus.rl_enabled);
  const cfgRl = !!(state.rlStatus && state.rlStatus.enabled);
  if (!trainRl && !cfgRl) { card.hidden = true; return; }
  card.hidden = false;

  const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v ?? "—"; };
  const ts = trainStatus || {};
  setText("rlEvents", ts.rl_events_total ?? 0);
  setText("rlSteps", ts.rl_steps_total ?? 0);
  setText("rlBuffer", `${ts.rl_buffer_size ?? 0}/${ts.rl_buffer_capacity ?? 0}`);
  setText("rlLambdaBc", isFiniteNum(ts.rl_lambda_bc) ? ts.rl_lambda_bc.toFixed(3) : "—");
  setText("rlEpsProp", isFiniteNum(ts.rl_epsilon_proposing) ? ts.rl_epsilon_proposing.toFixed(3) : "—");
  setText("rlEpsDrive", isFiniteNum(ts.rl_epsilon_driving) ? ts.rl_epsilon_driving.toFixed(3) : "—");
  setText("rlLossTd", isFiniteNum(ts.rl_last_loss_td) ? ts.rl_last_loss_td.toFixed(3) : "—");
  setText("rlLossBc", isFiniteNum(ts.rl_last_loss_bc_kl) ? ts.rl_last_loss_bc_kl.toFixed(3) : "—");
  setText("rlLossEwc", isFiniteNum(ts.rl_last_loss_ewc) ? ts.rl_last_loss_ewc.toFixed(3) : "—");
  setText("rlQMean", isFiniteNum(ts.rl_last_q_mean) ? ts.rl_last_q_mean.toFixed(3) : "—");
  setText("rlRewardMean", isFiniteNum(ts.rl_last_reward_mean) ? ts.rl_last_reward_mean.toFixed(3) : "—");
  // Meta line: training-reported counts, plus a "waiting" hint when we
  // toggled RL on but training hasn't booted yet.
  let meta = `${ts.rl_events_total || 0} events · ${ts.rl_steps_total || 0} steps`;
  if (cfgRl && !trainRl) meta += " · waiting for training to start";
  document.getElementById("rlMeta").textContent = meta;

  // Reward decomposition (last admitted REAL shift -- pseudo events
  // are excluded so the panel header "Last shift" stays accurate;
  // pseudo HOLD-at-redline penalties show up in Component means and
  // the trend chart but not as "the last shift you made").
  if (rlMetrics && rlMetrics.events && rlMetrics.events.length) {
    const realShifts = rlMetrics.events.filter((e) => !e.pseudo);
    const last = realShifts.length
      ? realShifts[realShifts.length - 1]
      : rlMetrics.events[rlMetrics.events.length - 1];
    renderRewardDecomp("rlRewardDecomp", last.components, "total");
  } else {
    renderRewardDecomp("rlRewardDecomp", {}, null);
  }
  // Component means panel (averaged across recent events)
  renderRewardDecomp("rlCompMeans", (rlMetrics && rlMetrics.component_means) || {}, null);

  // Reward histogram (last 100 events)
  const histEl = document.getElementById("rlHistogram");
  histEl.innerHTML = "";
  if (rlMetrics && rlMetrics.events && rlMetrics.events.length) {
    const rewards = rlMetrics.events.slice(-100).map((e) => e.reward);
    const lo = Math.min(...rewards, -3), hi = Math.max(...rewards, 1);
    const n_bins = 20;
    const bins = new Array(n_bins).fill(0);
    for (const r of rewards) {
      const idx = Math.max(0, Math.min(n_bins - 1, Math.floor(((r - lo) / (hi - lo)) * n_bins)));
      bins[idx]++;
    }
    const maxCount = Math.max(1, ...bins);
    for (let i = 0; i < n_bins; i++) {
      const col = document.createElement("div");
      col.className = "hist-col";
      col.style.height = `${(bins[i] / maxCount) * 64}px`;
      const center = lo + (i + 0.5) * (hi - lo) / n_bins;
      col.title = `${center.toFixed(2)}: ${bins[i]}`;
      if (center < 0) col.classList.add("neg");
      histEl.appendChild(col);
    }
  }

  // Reward trend chart (rolling mean + raw points)
  updateRLRewardChart(rewardTrend);
  // Loss components chart
  updateRLLossChart(lossTrend);

  // Per-car summary table
  const pcBody = document.querySelector("#rlPerCarTable tbody");
  pcBody.innerHTML = "";
  for (const row of (perCar || []).slice(0, 10)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.car_ordinal}</td>
      <td>${row.n_events}</td>
      <td>${row.n_pseudo}</td>
      <td class="${row.reward_mean >= 0 ? 'pos-text' : 'neg-text'}">${row.reward_mean.toFixed(3)}</td>
      <td>${row.reward_p25.toFixed(3)}</td>
      <td>${row.reward_p50.toFixed(3)}</td>
      <td>${row.reward_p75.toFixed(3)}</td>
    `;
    pcBody.appendChild(tr);
  }

  // Disagreement table
  const tbody = document.querySelector("#rlDisagreeTable tbody");
  tbody.innerHTML = "";
  for (const d of (disagreement || []).slice(0, 15)) {
    const tr = document.createElement("tr");
    const proposedLabel = ["HOLD", "UP", "DOWN"][d.proposed_action] || "?";
    const actualLabel = ["HOLD", "UP", "DOWN"][d.action] || "?";
    const t = new Date((d.t || 0) * 1000).toLocaleTimeString();
    tr.innerHTML = `
      <td>${t}</td>
      <td>${d.car_ordinal}</td>
      <td>${d.gear}</td>
      <td>${Math.round(d.rpm)}</td>
      <td class="action-${proposedLabel.toLowerCase()}">${proposedLabel}</td>
      <td class="action-${actualLabel.toLowerCase()}">${actualLabel}</td>
      <td>${d.safety_override || ""}</td>
    `;
    tbody.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

window.addEventListener("load", () => {
  wireControls();
  connectStatusWS();
  switchLogTab("telemetry");
  pollHeavy();
  setInterval(pollHeavy, 4000);
});
