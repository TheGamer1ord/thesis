"""
Build the one-page demo.

USB copy: flows are baked in (short mix).
Live talk: Ask the model hits /api/think and the net actually runs.
"""

import json
from pathlib import Path


def write_demo_page(flows, poison_rows, path: Path):
    html = PAGE
    html = html.replace("__FLOWS_JSON__", json.dumps(flows))
    html = html.replace("__POISON_JSON__", json.dumps(poison_rows))
    path.write_text(html, encoding="utf-8")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Thesis live demo</title>
  <style>
    body { font-family: Georgia, "Times New Roman", serif; margin: 0; background: #f3f1ea; color: #222; }
    header { background: #3b1f1f; color: #f3f1ea; padding: 16px 22px; }
    header h1 { margin: 0 0 4px; font-size: 22px; }
    header p { margin: 0; font-size: 14px; max-width: 900px; line-height: 1.35; }
    nav { padding: 10px 22px; background: #efe8d8; }
    nav button { font: inherit; margin-right: 8px; padding: 6px 12px; cursor: pointer; }
    nav button.on { background: #3b1f1f; color: #f3f1ea; }
    .panel { display: none; padding: 16px 22px 36px; }
    .panel.on { display: block; }
    .note { background: #fff6d6; border: 1px solid #e0c36a; padding: 8px 12px; margin-bottom: 14px; font-size: 14px; }
    .live { background: #e4f0e4; border: 1px solid #6a9a6a; padding: 8px 12px; margin-bottom: 14px; font-size: 14px; }
    .dead { background: #f8d0d0; border: 1px solid #a11; padding: 8px 12px; margin-bottom: 14px; font-size: 14px; }
    .sites { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .site { width: 88px; text-align: center; padding: 8px 4px; background: white; border: 2px solid #ccc; border-radius: 8px; font-size: 13px; }
    .site.now { border-color: #c90; background: #fff3c4; }
    .site.hit { border-color: #a11; background: #f8d0d0; }
    .site.cheat { border-color: #a11; background: #f8d0d0; }
    .controls button { font: inherit; margin-right: 6px; margin-bottom: 6px; padding: 8px 14px; cursor: pointer; }
    .controls .big { font-size: 16px; font-weight: bold; padding: 10px 16px; }
    .banner { font-size: 26px; font-weight: bold; padding: 14px; margin: 12px 0; letter-spacing: 1px; }
    .banner.attack { background: #a11; color: white; }
    .banner.ok { background: #2d6a4f; color: white; }
    .banner.wait { background: #ddd; color: #444; }
    .card { background: white; border: 1px solid #d8d2c4; padding: 12px; }
    table { border-collapse: collapse; }
    th { text-align: left; padding-right: 18px; color: #555; font-weight: normal; }
    .log { margin-top: 12px; font-size: 14px; }
    .log div { padding: 3px 0; border-bottom: 1px solid #eee; }
    .story { display: flex; gap: 18px; flex-wrap: wrap; }
    .story .box { background: white; border: 1px solid #d8d2c4; padding: 12px; flex: 1; min-width: 260px; }
    .empty-chart { height: 160px; border: 2px dashed #bbb; display: flex; align-items: center; justify-content: center; color: #666; text-align: center; padding: 12px; }
    svg { width: 100%; height: 180px; background: white; border: 1px solid #d8d2c4; }
    .barwrap { height: 16px; background: #eee; margin: 3px 0 10px; max-width: 420px; }
    .bar { height: 16px; background: #a11; }
    .bar.ok { background: #2d6a4f; }
    .muted { color: #666; font-size: 13px; }
    h3 { margin: 16px 0 8px; font-size: 16px; }
  </style>
</head>
<body>
  <header>
    <h1>Ten sites, one shared detector</h1>
    <p>
      The net scores official UNSW-NB15 <i>test</i> rows (not training).
      This is not live wifi. The ten desks are pretend sites. No IP in the csv.
    </p>
  </header>
  <nav>
    <button id="tab-watch" class="on" onclick="showTab('watch')">1. Ask the model</button>
    <button id="tab-story" onclick="showTab('story')">2. The cheating story</button>
  </nav>

  <section id="watch" class="panel on">
    <div id="live-flag" class="note">checking if the net is loaded...</div>
    <div class="note">
      Say this: these rows were not used to train. I hide the answer.
      I press Ask the model. Two numbers come out (benign vs attack).
      Then I check the notebook. Sometimes the net is wrong. That is the point of F1 / FPR.
    </div>
    <div id="sites" class="sites"></div>
    <div class="controls">
      <button class="big" id="ask-btn" onclick="askModel()">Ask the model</button>
      <button class="big" id="check-btn" onclick="checkNotebook()" disabled>Check the notebook</button>
    </div>
    <div id="banner" class="banner wait">Ask the model — the answer is hidden</div>
    <div class="card">
      <p class="muted" id="run-note">waiting</p>
      <p>P(benign)</p>
      <div class="barwrap"><div class="bar ok" id="bar-benign" style="width:0%"></div></div>
      <p>P(attack)</p>
      <div class="barwrap"><div class="bar" id="bar-attack" style="width:0%"></div></div>
      <table>
        <tr><th>Site</th><td id="c-site">-</td></tr>
        <tr><th>Protocol / service / state</th><td id="c-flow">-</td></tr>
        <tr><th>Duration</th><td id="c-dur">-</td></tr>
        <tr><th>Packets src → dst</th><td id="c-pkts">-</td></tr>
        <tr><th>Bytes src → dst</th><td id="c-bytes">-</td></tr>
        <tr><th>How sure</th><td id="c-sure">-</td></tr>
        <tr><th>Row id</th><td id="c-id">-</td></tr>
        <tr><th>Dataset answer</th><td id="c-family">hidden</td></tr>
      </table>
    </div>
    <div class="log" id="log"></div>

    <h3>Optional: short mix of easy examples (not the judge test)</h3>
    <div class="controls">
      <button onclick="play()">Play mix</button>
      <button onclick="pause()">Pause</button>
      <button onclick="nextOne()">Next</button>
      <button onclick="resetDemo()">Reset mix</button>
    </div>
  </section>

  <section id="story" class="panel">
    <div class="note">
      This tab is the thesis story, not live numbers.
      Three schools change one attack name to "fine" before they teach.
      We do not put made-up F1 on the chart.
    </div>
    <div class="story">
      <div class="box">
        <p><b>Ten schools.</b> Three of them (1, 2, 3) are cheating.</p>
        <div id="cheat-sites" class="sites"></div>
        <p>
          They take Exploits homework and write "this is normal".
          Then they send their brain notes. If we just average notes,
          the shared brain can forget Exploits. Accuracy can still look high.
        </p>
        <p>
          The teacher can throw away notes that look weird
          (far from the middle). That is the cheap check.
        </p>
      </div>
      <div class="box">
        <p><b>Hidden-class F1 goes here after the federated runs.</b></p>
        <div id="chart-slot"></div>
      </div>
    </div>
  </section>

  <script>
    const FLOWS = __FLOWS_JSON__;
    const POISON = __POISON_JSON__;
    let i = -1;
    let timer = null;
    let live = false;

    function showTab(name) {
      document.getElementById("watch").className = name === "watch" ? "panel on" : "panel";
      document.getElementById("story").className = name === "story" ? "panel on" : "panel";
      document.getElementById("tab-watch").className = name === "watch" ? "on" : "";
      document.getElementById("tab-story").className = name === "story" ? "on" : "";
    }

    function drawSites() {
      const hold = document.getElementById("sites");
      hold.innerHTML = "";
      for (let s = 1; s <= 10; s++) {
        const d = document.createElement("div");
        d.className = "site";
        d.id = "site-" + s;
        d.innerHTML = "Site " + s + "<br><small>desk</small>";
        hold.appendChild(d);
      }
      const cheat = document.getElementById("cheat-sites");
      cheat.innerHTML = "";
      for (let s = 1; s <= 10; s++) {
        const d = document.createElement("div");
        d.className = "site" + (s <= 3 ? " cheat" : "");
        d.innerHTML = "Site " + s + (s <= 3 ? "<br><small>cheats</small>" : "<br><small>honest</small>");
        cheat.appendChild(d);
      }
    }

    function resetLights() {
      for (let s = 1; s <= 10; s++) {
        const el = document.getElementById("site-" + s);
        el.className = "site";
      }
    }

    function fillFlow(flow, hideLabel) {
      resetLights();
      const desk = document.getElementById("site-" + flow.site);
      desk.className = "site now" + (flow.predicted === "ATTACK" ? " hit" : "");
      const banner = document.getElementById("banner");
      if (flow.predicted === "ATTACK") {
        banner.className = "banner attack";
        banner.textContent = "ATTACK DETECTED  ·  " + (flow.p_attack * 100).toFixed(0) + "% sure";
      } else {
        banner.className = "banner ok";
        banner.textContent = "looks ok  ·  " + (flow.p_benign * 100).toFixed(0) + "% sure";
      }
      document.getElementById("c-site").textContent = "Site " + flow.site;
      document.getElementById("c-flow").textContent = flow.proto + " / " + flow.service + " / " + flow.state;
      document.getElementById("c-dur").textContent = flow.dur.toFixed(4) + " s";
      document.getElementById("c-pkts").textContent = flow.spkts + " → " + flow.dpkts;
      document.getElementById("c-bytes").textContent = flow.sbytes + " → " + flow.dbytes;
      document.getElementById("c-sure").textContent = (flow.p_attack * 100).toFixed(1) + "% attack";
      document.getElementById("c-id").textContent = flow.row_id;
      document.getElementById("bar-attack").style.width = (flow.p_attack * 100).toFixed(1) + "%";
      document.getElementById("bar-benign").style.width = (flow.p_benign * 100).toFixed(1) + "%";
      if (hideLabel) {
        document.getElementById("c-family").textContent = "hidden — press Check the notebook";
      } else {
        document.getElementById("c-family").textContent = flow.family + "  (" + flow.true_label + ")";
      }
    }

    async function ping() {
      const flag = document.getElementById("live-flag");
      try {
        const r = await fetch("/api/status");
        const j = await r.json();
        live = !!j.ok;
        flag.className = "live";
        flag.textContent = "LIVE. The net is loaded (" + j.n_features + " inputs, " + j.n_test + " test rows). " + j.split + ". Watch the black window too — it prints the two numbers.";
        document.getElementById("ask-btn").disabled = false;
      } catch (e) {
        live = false;
        flag.className = "dead";
        flag.textContent = "FROZEN COPY. The net is not running. For the judge, run: python demo\\run_demo.py  then use Ask the model.";
        document.getElementById("ask-btn").disabled = true;
        document.getElementById("check-btn").disabled = true;
      }
    }

    async function askModel() {
      if (!live) return;
      const r = await fetch("/api/think");
      const flow = await r.json();
      fillFlow(flow, true);
      document.getElementById("run-note").textContent =
        "The net just ran. " + flow.n_features + " numbers in, 2 numbers out. Forward pass " + flow.ms + " ms. Dataset answer is still hidden.";
      document.getElementById("check-btn").disabled = false;
      const line = document.createElement("div");
      line.textContent = "Site " + flow.site + "  ·  " + flow.predicted + "  ·  row " + flow.row_id + "  ·  answer hidden";
      document.getElementById("log").prepend(line);
    }

    async function checkNotebook() {
      if (!live) return;
      const r = await fetch("/api/check");
      const j = await r.json();
      if (!j.ok) return;
      document.getElementById("c-family").textContent = j.family + "  (" + j.true_label + ")  ·  " + j.verdict;
      const extra = document.getElementById("run-note");
      extra.textContent = extra.textContent + "  Notebook: " + j.family + " → " + j.verdict + ".";
      document.getElementById("log").firstChild.textContent =
        "Site " + j.site + "  ·  " + j.predicted + "  ·  " + j.family + "  ·  " + j.verdict;
    }

    function showFlow(flow) {
      const packed = {
        site: flow.site,
        predicted: flow.predicted,
        p_attack: flow.attack_prob,
        p_benign: 1 - flow.attack_prob,
        proto: flow.proto,
        service: flow.service,
        state: flow.state,
        dur: flow.dur,
        spkts: flow.spkts,
        dpkts: flow.dpkts,
        sbytes: flow.sbytes,
        dbytes: flow.dbytes,
        row_id: flow.row_id,
        family: flow.family,
        true_label: flow.true_label
      };
      fillFlow(packed, false);
      document.getElementById("run-note").textContent = "short mix (easy examples, answers shown)";
      const line = document.createElement("div");
      line.textContent = "Site " + flow.site + "  ·  " + flow.predicted + "  ·  " + flow.family;
      document.getElementById("log").prepend(line);
    }

    function nextOne() {
      if (i >= FLOWS.length - 1) {
        pause();
        document.getElementById("banner").className = "banner wait";
        document.getElementById("banner").textContent = "end of the short mix — reset to play again";
        return;
      }
      i += 1;
      showFlow(FLOWS[i]);
    }

    function play() {
      if (timer) return;
      if (i >= FLOWS.length - 1) resetDemo();
      nextOne();
      timer = setInterval(nextOne, 1100);
    }

    function pause() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
    }

    function resetDemo() {
      pause();
      i = -1;
      resetLights();
      document.getElementById("log").innerHTML = "";
      document.getElementById("banner").className = "banner wait";
      document.getElementById("banner").textContent = "Ask the model — the answer is hidden";
      document.getElementById("c-site").textContent = "-";
      document.getElementById("c-family").textContent = "hidden";
      document.getElementById("c-flow").textContent = "-";
      document.getElementById("c-dur").textContent = "-";
      document.getElementById("c-pkts").textContent = "-";
      document.getElementById("c-bytes").textContent = "-";
      document.getElementById("c-sure").textContent = "-";
      document.getElementById("c-id").textContent = "-";
      document.getElementById("bar-attack").style.width = "0%";
      document.getElementById("bar-benign").style.width = "0%";
      document.getElementById("run-note").textContent = "waiting";
    }

    function drawChart() {
      const slot = document.getElementById("chart-slot");
      if (!POISON || POISON.length === 0) {
        slot.innerHTML = '<div class="empty-chart">Empty on purpose.<br>When federated/hidden_class_f1.csv exists, the three lines (clean, 30% FedAvg, 30% filter) will draw here.<br>Do not type made-up numbers.</div>';
        return;
      }
      const keys = ["clean_fedavg", "poison30_fedavg", "poison30_filter"];
      const colors = ["#2d6a4f", "#a11", "#1d4e89"];
      let max = 1;
      POISON.forEach(r => keys.forEach(k => { if (r[k] > max) max = r[k]; }));
      const w = 520, h = 180, p = 28;
      let svg = '<svg viewBox="0 0 ' + w + ' ' + h + '">';
      keys.forEach((k, ki) => {
        let d = "";
        POISON.forEach((r, i) => {
          const x = p + (i / Math.max(POISON.length - 1, 1)) * (w - 2 * p);
          const y = h - p - (r[k] / max) * (h - 2 * p);
          d += (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1) + " ";
        });
        svg += '<path d="' + d + '" fill="none" stroke="' + colors[ki] + '" stroke-width="2"/>';
      });
      svg += "</svg>";
      svg += '<p style="font-size:13px">green = clean FedAvg &nbsp; red = 30% poison FedAvg &nbsp; blue = 30% poison + filter</p>';
      slot.innerHTML = svg;
    }

    drawSites();
    drawChart();
    ping();
  </script>
</body>
</html>
"""
