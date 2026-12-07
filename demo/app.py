"""BioHaloRa scientific workspace: zero-dependency local/HTTP demo."""

import importlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
assistant = importlib.import_module("biohalora.assistant")
deterministic_answer, model_answer = assistant.deterministic_answer, assistant.model_answer
DOMAINS = ["acid_base", "enzyme_kinetics", "metabolic_stoichiometry",
           "molecular_formula", "thermodynamics"]
EXAMPLE = ("A purely competitive inhibitor acts on a Michaelis-Menten enzyme: "
           "Vmax=31 uM/s, Km=85 uM, S=22 uM, inhibitor=15.5 uM, Ki=25 uM. "
           "Find initial velocity in uM/s.")

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BioHaloRa — verifiable biochemical reasoning</title>
<style>
:root{--ink:#08111f;--panel:#101c2e;--panel2:#15243a;--line:#273a55;--text:#e8f0fb;--muted:#9fb0c8;--teal:#5eead4;--amber:#f6ad55;--red:#fb7185}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1200px 600px at 80% -10%,#16324a 0,var(--ink) 55%);color:var(--text);font:15px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:18px 6vw;border-bottom:1px solid var(--line);background:#08111fcc;backdrop-filter:blur(10px);position:sticky;top:0;z-index:2}
.brand{display:flex;gap:12px;align-items:center}.mark{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,var(--teal),#3b82f6);display:grid;place-items:center;color:#04101c;font-weight:800}
h1{font-size:18px;margin:0;letter-spacing:.2px}h2{font-size:15px;margin:0 0 12px;color:var(--muted);font-weight:600;letter-spacing:.4px;text-transform:uppercase}
main{max-width:1280px;margin:0 auto;padding:34px 6vw 70px}.hero{display:grid;grid-template-columns:1.15fr .85fr;gap:26px;align-items:end;margin-bottom:26px}
.hero p{color:var(--muted);max-width:680px;margin:8px 0 0}.badge{display:inline-flex;gap:8px;align-items:center;border:1px solid var(--line);background:var(--panel);color:var(--teal);padding:7px 11px;border-radius:999px;font-size:12px}
.grid{display:grid;grid-template-columns:1.05fr .95fr;gap:22px}.card{background:linear-gradient(180deg,var(--panel),#0d1726);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:0 20px 50px #0004}
label{display:block;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.5px;margin:14px 0 6px}
select,textarea,button{width:100%;border-radius:10px;border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:11px 12px;font:inherit}
textarea{min-height:150px;resize:vertical}button{cursor:pointer;background:linear-gradient(135deg,var(--teal),#38bdf8);color:#04101c;font-weight:800;border:0;margin-top:14px}
button:disabled{opacity:.55;cursor:wait}.row{display:flex;gap:10px}.row button{width:auto;padding:10px 16px}
.status{margin-top:12px;border-radius:10px;padding:10px 12px;border:1px solid var(--line);background:#0b1626;color:var(--muted);font-size:13px}
.ok{border-color:#1f6f63;color:var(--teal)}.warn{border-color:#7c5a26;color:var(--amber)}.bad{border-color:#7f2a3b;color:var(--red)}
pre{white-space:pre-wrap;word-break:break-word;background:#081321;border:1px solid var(--line);border-radius:10px;padding:14px;max-height:320px;overflow:auto;font:12.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;color:#cfe1f7}
.metric{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.metric div{background:#0b1626;border:1px solid var(--line);border-radius:12px;padding:12px}.metric b{display:block;font-size:20px;color:var(--teal)}.metric span{color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:8px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600}td:not(:first-child){text-align:right}
.bar{height:8px;background:#1a2a40;border-radius:99px;overflow:hidden;margin-top:5px}.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--teal),#38bdf8)}
small,.muted{color:var(--muted)}footer{margin-top:34px;border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:12px}
@media(max-width:900px){.hero,.grid,.metric{grid-template-columns:1fr}header{padding:14px 5vw}main{padding:24px 5vw 50px}}
</style></head><body>
<header><div class="brand"><div class="mark">B</div><div><h1>BioHaloRa</h1><small>Post-training small language models for verifiable biochemical reasoning</small></div></div><span class="badge">verifier-first · Halo 1.3.0</span></header>
<main><section class="hero"><div><h1 style="font-size:30px;line-height:1.15">A scientific workspace that shows its work.</h1><p>Enter a fresh biochemical problem in natural language. BioHaloRa extracts explicit quantities, selects a family, computes independently and verifies the result. Model outputs and cached benchmark results are labelled separately.</p></div><div class="card"><div class="metric"><div><b>10.33%</b><span>V2 confirmatory</span></div><div><b>9.00%</b><span>base confirmatory</span></div><div><b>100%</b><span>tool-assisted (100 items)</span></div></div><small style="display:block;margin-top:10px">Three inference seeds; not independent training runs. Tool accuracy uses the deterministic parser + reference solver.</small></div></section>
<section class="grid"><div class="card"><h2>Problem workspace</h2>
<label for="domain">Scientific domain</label><select id="domain">""" + "".join(f'<option value="{d}">{d.replace("_"," ")}</option>' for d in DOMAINS) + r"""</select>
<label for="q">Problem input</label><textarea id="q">""" + EXAMPLE + r"""</textarea>
<div class="row"><button id="run">Run verified calculation</button><button id="example" style="background:#1a2a40;color:var(--text);border:1px solid var(--line)">Use example</button></div>
<div id="status" class="status">Ready. No answer is retrieved from a benchmark.</div>
<label>Equation and extraction trace</label><pre id="trace">Waiting for input.</pre></div>
<div class="card"><h2>Verification and model comparison</h2><div id="verdict" class="status">Not verified</div>
<label>Scientific assumptions</label><pre id="assumptions">Explicit user parameters only.</pre>
<label>BioHaloRa-V2 / base response</label><pre id="model">Live model unavailable in this local verifier-only session. Configure BIOHALORA_ADAPTER and a cached Qwen3-4B model for live inference.</pre>
<div class="row"><button id="download" style="background:#1a2a40;color:var(--text);border:1px solid var(--line)">Download report</button></div>
<small style="display:block;margin-top:12px">Distinct sources: <b>live verifier</b> (this panel), <b>live model</b> (only when configured), and <b>cached experiment</b> (dashboard).</small></div></section>
<section class="card" style="margin-top:22px"><h2>Experimental results dashboard</h2><div id="dashboard" class="muted">Loading measured results…</div></section>
<footer>Intended for research and education. Synthetic templates do not establish clinical or laboratory accuracy. Numerical and invalid-assumption reasoning remain weak. No hidden reference parameters are supplied to the system.</footer></main>
<script>
const example = """ + json.dumps(EXAMPLE) + r""";
const $ = id => document.getElementById(id);
$('example').onclick = () => { $('q').value = example; };
$('run').onclick = async () => {
  $('run').disabled = true; $('status').className = 'status'; $('status').textContent = 'Extracting quantities and verifying…';
  try {
    const res = await fetch('/api/solve', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:$('q').value,domain:$('domain').value})});
    const data = await res.json(); if (!res.ok) throw new Error(data.error || 'request failed');
    $('trace').textContent = JSON.stringify({family:data.family,extraction:data.extraction,parameters:data.parameters,independent_answer:data.answer,verification:data.verification},null,2);
    $('assumptions').textContent = data.assumptions + '\n\nLimitations: synthetic template problems; no clinical or laboratory claim.';
    $('model').textContent = data.model.status === 'live' ? data.model.response : 'Live model unavailable: ' + (data.model.reason || 'not configured');
    const invalid = data.answer && data.answer.status === 'invalid';
    $('status').className = 'status ' + (invalid ? 'warn' : 'ok'); $('status').textContent = invalid ? 'Invalid-assumption decision: ' + data.answer.reason : 'PASS — independently computed and verified';
    $('verdict').className = 'status ' + (invalid ? 'warn' : 'ok'); $('verdict').textContent = invalid ? 'Abstained from a numeric answer.' : 'Verified numeric result.';
    window.lastReport = data;
  } catch(e) { $('status').className='status bad'; $('status').textContent='Abstained: '+e.message; }
  finally { $('run').disabled = false; }
};
$('download').onclick = () => { const blob = new Blob([JSON.stringify(window.lastReport || {status:'no_report'},null,2)],{type:'application/json'}); const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='biohalora-report.json'; a.click(); };
fetch('/api/results').then(r=>r.json()).then(d=>{ let h='<table><tr><th>Dataset</th><th>Base</th><th>V1</th><th>V2</th></tr>'; d.table.forEach(r=>{h+=`<tr><td>${r.dataset}</td><td>${(r.base*100).toFixed(2)}%</td><td>${(r.v1*100).toFixed(2)}%</td><td>${(r.v2*100).toFixed(2)}%</td></tr>`}); h+='</table>'; if(d.confirmatory){h+=`<p><b>Confirmatory:</b> base ${(d.confirmatory.base*100).toFixed(2)}% vs V2 ${(d.confirmatory.v2*100).toFixed(2)}% (delta ${(d.confirmatory.delta*100).toFixed(2)} points; SD ${(d.confirmatory.sd*100).toFixed(2)}). Exploratory/confirmatory wording follows the frozen preregistration.</p>`} if(d.tools){h+=`<p><b>Tool-assisted:</b> deterministic solver ${(d.tools.solver*100).toFixed(0)}%; V2 + tools ${(d.tools.system*100).toFixed(0)}% on ${d.tools.items} confirmatory items. Standalone V2 ${(d.tools.v2*100).toFixed(2)}%.</p>`} h+='<p class="muted">Cached experimental results, not live inference. Three seeds are not independent training replicas.</p>'; $('dashboard').innerHTML=h; });
</script></body></html>"""


def results():
    table = []
    path = ROOT / "research/results/comparison-table.csv"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            dataset, base, v1, v2, *_ = line.split(",")
            table.append({"dataset": dataset, "base": float(base), "v1": float(v1), "v2": float(v2)})
    confirm = ROOT / "research/results/confirmatory-summary.json"
    tools = ROOT / "research/results/tool-evaluation.json"
    return {
        "table": table,
        "confirmatory": ({"base": json.loads(confirm.read_text())["base_accuracy_mean"],
                          "v2": json.loads(confirm.read_text())["lora_accuracy_mean"],
                          "delta": json.loads(confirm.read_text())["accuracy_delta"],
                          "sd": json.loads(confirm.read_text())["uncertainty"]["std_delta"]}
                         if confirm.is_file() else None),
        "tools": ({"items": json.loads(tools.read_text())["items"],
                   "solver": json.loads(tools.read_text())["deterministic_solver_accuracy"],
                   "system": json.loads(tools.read_text())["v2_plus_tools_accuracy"],
                   "v2": json.loads(tools.read_text())["standalone_v2_accuracy"]}
                  if tools.is_file() else None),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if urlparse(self.path).path == "/api/results":
            self._send(200, json.dumps(results()))
        elif urlparse(self.path).path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if urlparse(self.path).path != "/api/solve":
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            result = deterministic_answer(str(body.get("question", "")), body.get("domain"))
            try:
                result["model"] = model_answer(str(body.get("question", "")), os.environ.get("BIOHALORA_ADAPTER"))
            except Exception as exc:
                result["model"] = {"status": "unavailable", "reason": str(exc)[:200]}
            self._send(200, json.dumps(result))
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    sys.stdout.write(f"BioHaloRa demo listening on http://127.0.0.1:{port}\n")
    sys.stdout.flush()
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
