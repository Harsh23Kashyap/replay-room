import { calculate, partialTarget } from "./engine.mjs";
const $ = (id) => document.getElementById(id),
  names = [
    "Rollout-normalized",
    "Pooled-normalized",
    "Importance-weighted pooled",
  ];
let data,
  item,
  state = 0,
  action = 0,
  rounds = 4,
  timer = null,
  temperature = 0.125,
  visible = [],
  ready = false,
  loadEpoch = 0;
const notes = new Map(),
  clearedNotes = new Map();
const evidenceHash =
  "9b33bf27a4670de0a4be55d763f4bab54a96a2d127cc4f996c6109716f0501ea";
const number = (x, d = 4) => Number(x).toFixed(d),
  signed = (x) =>
    (x >= 0 ? "+" : "") +
    (Math.abs(x) > 0 && Math.abs(x) < 0.00005 ? x.toExponential(2) : number(x));
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = matchMedia("(prefers-reduced-motion: reduce)").matches
    ? "Next rollout"
    : "Play history";
  $("case-caption").setAttribute("aria-live", "polite");
}
function noteKey() {
  return `replay-room-note-${item.id}`;
}
function loadNote() {
  if (!notes.has(item.id)) {
    try {
      notes.set(item.id, localStorage.getItem(noteKey()) || "");
    } catch {
      notes.set(item.id, "");
    }
  }
  $("note").value = notes.get(item.id);
  $("save-status").textContent =
    "Notes belong to this saved case and stay in this browser.";
  $("undo-note").disabled = !clearedNotes.has(item.id);
}
function choose(id, options = {}) {
  if (!ready || !data) return;
  const selected = data.cases.find((c) => c.id === Number(id));
  if (!selected) return;
  stop();
  item = selected;
  rounds =
    Number.isInteger(options.rounds) &&
    options.rounds >= 0 &&
    options.rounds <= 4
      ? options.rounds
      : 4;
  temperature =
    Number.isFinite(options.temperature) &&
    options.temperature >= 0.02 &&
    options.temperature <= 2
      ? options.temperature
      : 0.125;
  state = [0, 1].includes(options.state) ? options.state : state;
  action = [0, 1, 2].includes(options.action) ? options.action : action;
  $("temperature").value = temperature;
  temperature = Number($("temperature").value);
  $("case").value = item.id;
  loadNote();
  render();
}
function filter(preferredId, options) {
  if (!ready || !data) return;
  stop();
  const mode = $("filter").value;
  visible = data.cases.filter(
    (c) =>
      mode === "all" ||
      (mode === "wins"
        ? c.arms[1].value > c.arms[0].value
        : c.arms[1].value < c.arms[0].value),
  );
  $("case").replaceChildren(
    ...visible.map(
      (c) =>
        new Option(`Case ${c.id + 1} · seed ${c.seed} · ε ${c.epsilon}`, c.id),
    ),
  );
  if (!visible.length) {
    item = null;
    $("case-caption").textContent =
      "No cases match this filter. Show all cases to continue.";
    $("case-review").hidden = true;
    $("previous").disabled = true;
    $("next-case").disabled = true;
    return;
  }
  $("case-review").hidden = false;
  const id = preferredId ?? item?.id;
  const selected = visible.find((c) => c.id === Number(id)) || visible[0];
  const preserve =
    options ||
    (item?.id === selected.id ? { rounds, temperature, state, action } : {});
  choose(selected.id, preserve);
}
function syncLink() {
  if (!ready || !item) return;
  const q = new URLSearchParams({
    case: String(item.id + 1),
    filter: $("filter").value,
    state: String(state),
    action: String(action),
    rounds: String(rounds),
    temperature: String(temperature),
  });
  history.replaceState(null, "", location.pathname + "?" + q + location.hash);
}
function drawSummary() {
  if (!ready || !data) return;
  const svg = document.querySelector(".interval"),
    width = Math.max(240, svg.clientWidth),
    [lo, hi] = data.summary.primary_seed_cluster_interval;
  const x = (v) => 24 + ((v - lo) / (hi - lo)) * (width - 48),
    mean = data.summary.primary_mean_value_delta;
  svg.setAttribute("viewBox", `0 0 ${width} 128`);
  svg.innerHTML = `<title id="ci-title">Mean reward difference and uncertainty</title><desc id="ci-desc">Mean ${mean}; seed-cluster 95 percent interval ${lo} to ${hi}. The interval includes zero.</desc><path d="M24 62H${width - 24}" class="axis"/><path d="M${x(0)} 35V92" class="zero"/><path d="M${x(lo)} 62H${x(hi)}M${x(lo)} 51V73M${x(hi)} 51V73" class="ci"/><circle cx="${x(mean)}" cy="62" r="6"/><text x="24" y="20">${lo.toFixed(5)}</text><text x="${width - 24}" y="20" text-anchor="end">+${hi.toFixed(5)}</text><text x="${x(0)}" y="103" text-anchor="middle">0</text><text x="${x(mean)}" y="122" text-anchor="middle">Mean +${mean.toFixed(5)}</text>`;
}
function render() {
  if (!ready || !item) return;
  $("temperature").setAttribute(
    "aria-valuetext",
    `${temperature.toFixed(3)} readout temperature`,
  );
  const delta = item.arms[1].value - item.arms[0].value,
    calculations = calculate(item, temperature),
    custom = Math.abs(temperature - 0.125) > 1e-10;
  $("case-caption").textContent =
    `Case ${item.id + 1} of 128 · seed ${item.seed} · exploration ε ${item.epsilon} · saved pooled − rollout reward ${signed(delta)} (${delta > 0 ? "pooled wins" : "pooled loses"})`;
  $("temp-value").textContent = number(temperature, 3);
  $("temperature-tag").textContent = custom
    ? "Your calculation"
    : "Saved temperature";
  $("calculation-note").textContent = custom
    ? "Your temperature calculation. Saved study findings above remain at 0.125."
    : "Saved study readout. Changes below are your calculation, not new experimental results.";
  document
    .querySelectorAll("[data-state]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(Number(b.dataset.state) === state)),
    );
  document
    .querySelectorAll("[data-action]")
    .forEach((b) =>
      b.setAttribute(
        "aria-pressed",
        String(Number(b.dataset.action) === action),
      ),
    );
  const extent = Math.max(
      ...item.round_moments.map((m) => Math.abs(m.mean) + m.sample_std),
      0.01,
    ),
    x = (v) => 100 + (v / extent) * 88;
  $("tapes").innerHTML = item.round_moments
    .map(
      (m, t) =>
        `<div class="tape ${t < rounds ? "active" : ""}"><div class="round-label">Round<br><strong>${t + 1}</strong></div><svg viewBox="0 0 200 35" role="img" aria-label="Round ${t + 1}: raw mean ${m.mean}, sample standard deviation ${m.sample_std}"><path class="axis" d="M4 17.5H196M100 3V32"/><path class="spread" d="M${x(m.mean - m.sample_std)} 17.5H${x(m.mean + m.sample_std)}"/><circle cx="${x(m.mean)}" cy="17.5" r="4"/></svg><small>μ ${number(m.mean)}<br>σ ${number(m.sample_std)}</small></div>`,
    )
    .join("");
  $("progress").textContent = `${rounds} / 4 shown`;
  const cells = item.contributions[state][action];
  $("trace-caption").textContent =
    `State ${state}, action ${"ABC"[action]} · reward ${number(item.rewards[state][action])}. Contributions use all four retained rounds as the denominator.`;
  $("contributions").innerHTML = cells
    .map(
      (c, t) =>
        `<tr><td>${t + 1}${t < rounds ? " · shown" : ""}</td><td>${c.count}</td><td>${c.raw_mean === null ? "No samples" : number(c.raw_mean)}</td>${[
          0, 1, 2,
        ]
          .map((k) => {
            const denominator = cells.reduce((s, v) => s + v.weights[k], 0);
            return `<td>${number(denominator ? c.weighted_sums[k] / denominator : 0)}</td>`;
          })
          .join("")}</tr>`,
    )
    .join("");
  $("policies").innerHTML = calculations
    .map(
      (calc, k) =>
        `<div class="policy" data-arm="${calc.arm}"><div class="policy-title"><span>${names[k]}</span><strong>${number(calc.value)} mean reward</strong></div>${calc.probabilities[state].map((p, a) => `<div class="prob-row"><span>${"ABC"[a]}</span><div class="prob-track"><div class="prob-fill" style="width:${p * 100}%"></div></div><span class="prob-number">${number(p * 100, 1)}%</span></div>`).join("")}</div>`,
    )
    .join("");
  $("target-trace").innerHTML =
    `<p class="eyebrow">Action ${"ABC"[action]} · ${rounds}/4 round contributions</p>` +
    item.arms
      .map(
        (arm, k) =>
          `<div class="target-row"><span>${names[k]}</span><strong>${number(partialTarget(item, state, action, k, rounds))} / ${number(arm.scores[state][action])}</strong></div>`,
      )
      .join("");
  $("coverage").textContent =
    `Selected cell: ${item.arms[0].counts[state][action]} samples. IPS effective sample size ${number(item.arms[2].effective_samples[state][action], 1)}; maximum inverse behavior weight ${number(item.arms[2].max_weight, 1)}.`;
  $("native").innerHTML = item.arms
    .map(
      (arm, k) =>
        `<div class="native-row">${names[k]} · native loss ${number(arm.native_loss)}<code>State ${state} scores after one step: ${arm.native_step_scores[state].map((v) => number(v, 6)).join(", ")}</code></div>`,
    )
    .join("");
  $("previous").disabled = visible.indexOf(item) === 0;
  $("next-case").disabled = visible.indexOf(item) === visible.length - 1;
  document
    .querySelectorAll("[data-case]")
    .forEach((b) =>
      b.classList.toggle("selected", Number(b.dataset.case) === item.id),
    );
  $("undo-note").disabled = !clearedNotes.has(item.id);
  syncLink();
}
function outcomes() {
  const deltas = data.cases.map((c) => c.arms[1].value - c.arms[0].value),
    max = Math.max(...deltas.map(Math.abs));
  $("outcome-plot").replaceChildren(
    ...data.cases.map((c, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.case = c.id;
      b.className = deltas[i] < 0 ? "loss" : "";
      b.style.setProperty("--height", `${(Math.abs(deltas[i]) / max) * 36}px`);
      b.setAttribute(
        "aria-label",
        `Case ${c.id + 1}: pooled minus rollout ${signed(deltas[i])}`,
      );
      b.title = b.getAttribute("aria-label");
      b.onclick = () => {
        if (!ready) return;
        $("filter").value = "all";
        filter(c.id);
        $("desk").scrollIntoView({
          behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
            ? "auto"
            : "smooth",
        });
        $("case").focus({ preventScroll: true });
      };
      return b;
    }),
  );
  $("outcome-rows").innerHTML = data.cases
    .map(
      (c, i) =>
        `<tr><td>${c.id + 1}</td><td>${c.seed}</td><td>${c.epsilon}</td><td>${signed(deltas[i])}</td></tr>`,
    )
    .join("");
}
function download(name, body, type) {
  if (!ready || !item) return;
  const url = URL.createObjectURL(new Blob([body], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $("save-status").textContent = "Export prepared for download.";
}
$("export-json").onclick = () => {
  if (!ready || !item) return;
  download(
    `replay-room-case-${item.id + 1}.json`,
    JSON.stringify(
      {
        project: "Replay Room",
        source: data.source,
        paper: data.paper,
        protocol_commit: data.protocol_commit,
        saved_case: item,
        selection: { state, action, rounds, filter: $("filter").value },
        review_url: location.href,
        note: $("note").value,
        user_calculation: {
          temperature,
          arms: calculate(item, temperature),
          separate_from_saved_study: Math.abs(temperature - 0.125) > 1e-10,
        },
      },
      null,
      2,
    ),
    "application/json",
  );
};
$("export-csv").onclick = () => {
  if (!ready || !item) return;
  const calc = calculate(item, temperature),
    rows = [
      [
        "case",
        "arm",
        "state",
        "action",
        "reward",
        "saved_score",
        "saved_probability",
        "calculated_probability",
        "temperature",
        "cell_count",
        "calculated_value",
      ],
    ];
  item.arms.forEach((arm, k) => {
    for (let s = 0; s < 2; s++)
      for (let a = 0; a < 3; a++)
        rows.push([
          item.id + 1,
          arm.arm,
          s,
          "ABC"[a],
          item.rewards[s][a],
          arm.scores[s][a],
          arm.probabilities[s][a],
          calc[k].probabilities[s][a],
          temperature,
          arm.counts[s][a],
          calc[k].value,
        ]);
  });
  download(
    `replay-room-case-${item.id + 1}.csv`,
    rows.map((r) => r.join(",")).join("\n") + "\n",
    "text/csv",
  );
};
function saveNote() {
  if (!ready || !item) return false;
  notes.set(item.id, $("note").value);
  try {
    localStorage.setItem(noteKey(), $("note").value);
    $("save-status").textContent = "Note saved for this case on this device.";
    return true;
  } catch {
    $("save-status").textContent =
      "Storage is unavailable. This tab retains the case note; export it before closing.";
    return false;
  }
}
$("note").oninput = saveNote;
$("clear-note").onclick = () => {
  if (!ready || !item) return;
  clearedNotes.set(item.id, $("note").value);
  $("note").value = "";
  const stored = saveNote();
  $("undo-note").disabled = false;
  $("save-status").textContent =
    (stored
      ? "Note cleared for this case."
      : "Note cleared in this tab; storage is unavailable.") +
    " Undo is available.";
  $("note").focus();
};
$("undo-note").onclick = () => {
  if (!ready || !item || !clearedNotes.has(item.id)) return;
  $("note").value = clearedNotes.get(item.id);
  clearedNotes.delete(item.id);
  saveNote();
  $("undo-note").disabled = true;
  $("note").focus();
};
$("filter").onchange = () => filter();
$("case").onchange = () => choose($("case").value);
$("previous").onclick = () => {
  if (ready && item && visible.indexOf(item) > 0)
    choose(visible[visible.indexOf(item) - 1].id);
};
$("next-case").onclick = () => {
  if (ready && item && visible.indexOf(item) < visible.length - 1)
    choose(visible[visible.indexOf(item) + 1].id);
};
for (const b of document.querySelectorAll("[data-state]"))
  b.onclick = () => {
    if (!ready || !item) return;
    stop();
    state = Number(b.dataset.state);
    render();
  };
for (const b of document.querySelectorAll("[data-action]"))
  b.onclick = () => {
    if (!ready || !item) return;
    stop();
    action = Number(b.dataset.action);
    render();
  };
$("temperature").oninput = () => {
  if (!ready || !item) return;
  stop();
  temperature = Number($("temperature").value);
  render();
};
$("reset-temperature").onclick = () => {
  if (!ready || !item) return;
  stop();
  temperature = 0.125;
  $("temperature").value = temperature;
  render();
};
$("step").onclick = () => {
  if (!ready || !item) return;
  stop();
  rounds = rounds === 4 ? 1 : rounds + 1;
  render();
};
$("rewind").onclick = () => {
  if (!ready || !item) return;
  stop();
  rounds = 0;
  render();
};
$("play").onclick = () => {
  if (!ready || !item) return;
  if (timer) {
    stop();
    return;
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    rounds = rounds === 4 ? 1 : rounds + 1;
    render();
    return;
  }
  rounds = 0;
  render();
  $("case-caption").setAttribute("aria-live", "off");
  $("play").textContent = "Stop history";
  timer = setInterval(() => {
    rounds++;
    render();
    if (rounds === 4) stop();
  }, 900);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
new IntersectionObserver(
  (entries) => {
    if (!entries[0].isIntersecting) stop();
  },
  { threshold: 0 },
).observe($("tapes"));
$("theme").onclick = () => {
  const light = document.body.classList.toggle("light");
  $("theme").textContent = light ? "Dark view" : "Light view";
  $("theme").setAttribute("aria-pressed", String(light));
};
function lock(yes) {
  for (const e of document.querySelectorAll(
    "#desk button,#desk select,#desk input,#desk textarea,#outcomes button",
  ))
    e.disabled = yes;
}
async function load() {
  const token = ++loadEpoch,
    previous =
      ready && item
        ? {
            id: item.id,
            filter: $("filter").value,
            state,
            action,
            rounds,
            temperature,
          }
        : null;
  ready = false;
  item = null;
  stop();
  lock(true);
  $("desk").hidden = true;
  $("outcomes").hidden = true;
  $("retry").hidden = true;
  $("loading-preview").hidden = false;
  $("load-state").textContent = "Loading and verifying saved evidence…";
  try {
    const response = await fetch("data.json", { cache: "no-cache" });
    if (!response.ok) throw Error("HTTP " + response.status);
    const bytes = await response.arrayBuffer();
    const actual = [
      ...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    ]
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("");
    if (actual !== evidenceHash)
      throw Error("Saved evidence hash does not match");
    const incoming = JSON.parse(new TextDecoder().decode(bytes));
    if (incoming.cases?.length !== 128)
      throw Error("Saved evidence is incomplete");
    if (token !== loadEpoch) return;
    data = incoming;
    ready = true;
    lock(false);
    $("loading-preview").hidden = true;
    $("load-state").textContent = "Saved evidence verified.";
    $("desk").hidden = false;
    $("outcomes").hidden = false;
    const q = new URLSearchParams(location.search),
      mode = previous?.filter || q.get("filter");
    $("filter").value = ["all", "wins", "losses"].includes(mode) ? mode : "all";
    outcomes();
    drawSummary();
    filter(
      previous?.id ?? (q.has("case") ? Number(q.get("case")) - 1 : 0),
      previous || {
        state: Number(q.get("state")),
        action: Number(q.get("action")),
        rounds: q.has("rounds") ? Number(q.get("rounds")) : 4,
        temperature: q.has("temperature")
          ? Number(q.get("temperature"))
          : 0.125,
      },
    );
  } catch (error) {
    if (token !== loadEpoch) return;
    ready = false;
    data = null;
    item = null;
    stop();
    lock(true);
    $("desk").hidden = true;
    $("outcomes").hidden = true;
    $("load-state").textContent =
      "Saved evidence could not load. " +
      error.message +
      ". Retry to restore the inspector.";
    $("loading-preview").hidden = true;
    $("retry").hidden = false;
  }
}
$("retry").onclick = async () => {
  await load();
  if (ready && item) $("case-caption").focus();
};
matchMedia("(prefers-reduced-motion: reduce)").addEventListener("change", stop);
$("note").addEventListener("focus", stop);
window.addEventListener("resize", drawSummary);
load();
