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
  visible = [];
const number = (x, d = 4) => Number(x).toFixed(d),
  signed = (x) =>
    (x >= 0 ? "+" : "") +
    (Math.abs(x) > 0 && Math.abs(x) < 0.00005 ? x.toExponential(2) : number(x));
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play history";
}
function noteKey() {
  return `replay-room-note-${item.id}`;
}
function loadNote() {
  try {
    $("note").value = localStorage.getItem(noteKey()) || "";
    $("save-status").textContent = "";
  } catch {
    $("save-status").textContent =
      "Local notes are unavailable in this browser.";
  }
}
function choose(id) {
  stop();
  item = data.cases.find((c) => c.id === Number(id));
  rounds = 4;
  temperature = 0.125;
  $("temperature").value = temperature;
  $("case").value = item.id;
  loadNote();
  render();
}
function filter() {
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
    $("case-caption").textContent = "No cases match this filter.";
    return;
  }
  choose(visible.some((c) => c.id === item?.id) ? item.id : visible[0].id);
}
function render() {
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
        `<div class="tape ${t < rounds ? "active" : ""}"><div class="round-label">Round<br><strong>${t + 1}</strong></div><svg viewBox="0 0 200 35" role="img" aria-label="Round ${t + 1}: raw mean ${number(m.mean)}, sample standard deviation ${number(m.sample_std)}"><path class="axis" d="M4 17.5H196M100 3V32"/><path class="spread" d="M${x(m.mean - m.sample_std)} 17.5H${x(m.mean + m.sample_std)}"/><circle cx="${x(m.mean)}" cy="17.5" r="4"/></svg><small>μ ${number(m.mean, 2)}<br>σ ${number(m.sample_std, 2)}</small></div>`,
    )
    .join("");
  $("progress").textContent = `${rounds} / 4 retained`;
  const cells = item.contributions[state][action];
  $("trace-caption").textContent =
    `State ${state}, action ${"ABC"[action]} · reward ${number(item.rewards[state][action])}. Contributions use all four retained rounds as the denominator.`;
  $("contributions").innerHTML = cells
    .map(
      (c, t) =>
        `<tr><td>${t + 1}${t < rounds ? " · shown" : ""}</td><td>${c.count}</td><td>${c.raw_mean === null ? "No samples" : number(c.raw_mean)}</td>${[0, 1].map((k) => `<td>${number(c.weighted_sums[k] / cells.reduce((s, v) => s + v.weights[k], 0))}</td>`).join("")}</tr>`,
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
      b.style.setProperty(
        "--height",
        `${5 + (Math.abs(deltas[i]) / max) * 31}px`,
      );
      b.setAttribute(
        "aria-label",
        `Case ${c.id + 1}: pooled minus rollout ${signed(deltas[i])}`,
      );
      b.title = b.getAttribute("aria-label");
      b.onclick = () => {
        $("filter").value = "all";
        filter();
        choose(c.id);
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
  const url = URL.createObjectURL(new Blob([body], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $("save-status").textContent = "Export prepared for download.";
}
$("export-json").onclick = () =>
  download(
    `replay-room-case-${item.id + 1}.json`,
    JSON.stringify(
      {
        project: "Replay Room",
        source: data.source,
        paper: data.paper,
        protocol_commit: data.protocol_commit,
        saved_case: item,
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
$("export-csv").onclick = () => {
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
$("note").oninput = () => {
  try {
    localStorage.setItem(noteKey(), $("note").value);
    $("save-status").textContent = "Note saved on this device.";
  } catch {
    $("save-status").textContent =
      "Could not save locally; export your note instead.";
  }
};
$("clear-note").onclick = () => {
  $("note").value = "";
  try {
    localStorage.removeItem(noteKey());
    $("save-status").textContent = "Note cleared.";
  } catch {
    $("save-status").textContent = "Local storage is unavailable.";
  }
};
$("filter").onchange = filter;
$("case").onchange = () => choose($("case").value);
$("previous").onclick = () => choose(visible[visible.indexOf(item) - 1].id);
$("next-case").onclick = () => choose(visible[visible.indexOf(item) + 1].id);
for (const b of document.querySelectorAll("[data-state]"))
  b.onclick = () => {
    state = Number(b.dataset.state);
    render();
  };
for (const b of document.querySelectorAll("[data-action]"))
  b.onclick = () => {
    action = Number(b.dataset.action);
    render();
  };
$("temperature").oninput = () => {
  temperature = Number($("temperature").value);
  render();
};
$("reset-temperature").onclick = () => {
  temperature = 0.125;
  $("temperature").value = temperature;
  render();
};
$("step").onclick = () => {
  stop();
  rounds = rounds === 4 ? 1 : rounds + 1;
  render();
};
$("rewind").onclick = () => {
  stop();
  rounds = 0;
  render();
};
$("play").onclick = () => {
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
async function load() {
  try {
    const response = await fetch("data.json", { cache: "no-cache" });
    if (!response.ok) throw new Error("Saved evidence did not load.");
    data = await response.json();
    if (data.cases?.length !== 128)
      throw new Error("Saved evidence is incomplete.");
    $("load-state").replaceChildren();
    $("desk").hidden = false;
    $("outcomes").hidden = false;
    outcomes();
    filter();
  } catch {
    $("load-state").textContent = "Saved evidence could not be loaded. ";
    const b = document.createElement("button");
    b.textContent = "Retry loading evidence";
    b.onclick = load;
    $("load-state").append(b);
  }
}
load();
