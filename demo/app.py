"""BioHaloRa scientific workspace: verifier-first demo server (stdlib only)."""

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

DOMAINS = {
    "acid_base": {
        "label": "Acid-base chemistry",
        "sample": "family=strong_acid_ph concentration=0.01",
        "note": "Strong-acid pH from an explicit molar concentration.",
    },
    "enzyme_kinetics": {
        "label": "Enzyme kinetics",
        "sample": ("A purely competitive inhibitor acts on a Michaelis-Menten enzyme: "
                   "Vmax=31 uM/s, Km=85 uM, S=22 uM, inhibitor=15.5 uM, Ki=25 uM. "
                   "Find initial velocity in uM/s."),
        "note": "Competitive inhibition; independent Michaelis-Menten recomputation.",
    },
    "metabolic_stoichiometry": {
        "label": "Metabolic stoichiometry",
        "sample": "family=alcohol_fermentation glucose=10",
        "note": "Anaerobic ethanol fermentation from glucose in mmol.",
    },
    "molecular_formula": {
        "label": "Molecular formula",
        "sample": "family=molar_mass carbon=6 hydrogen=12 oxygen=6",
        "note": "Molar mass of C6H12O6 from explicit atom counts.",
    },
    "thermodynamics": {
        "label": "Thermodynamics",
        "sample": "family=enthalpy_entropy temperature=298 enthalpy=-20 entropy=0.05",
        "note": "Gibbs free energy from enthalpy, entropy and temperature.",
    },
}

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BioHaloRa â€” Computational Biochemistry</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--soft:#f1f5f9;--accent:#1d4ed8;--accent2:#0f766e;--warn:#b45309;--bad:#b91c1c;--radius:10px}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--ink);font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.layout{display:grid;grid-template-columns:236px 1fr;min-height:100vh}
aside{background:var(--panel);border-right:1px solid var(--line);padding:18px 14px;position:sticky;top:0;height:100vh;display:flex;flex-direction:column;gap:18px}
.brand{display:flex;gap:10px;align-items:center;padding:2px 6px 14px;border-bottom:1px solid var(--line)}
.mark{width:30px;height:30px;border-radius:8px;background:linear-gradient(135deg,#1d4ed8,#0f766e);color:#fff;display:grid;place-items:center;font-weight:700;font-size:14px}
.brand b{display:block;font-size:14px;letter-spacing:.1px}.brand span{display:block;font-size:10.5px;color:var(--muted);letter-spacing:.2px}
nav{display:flex;flex-direction:column;gap:2px}
nav button{all:unset;cursor:pointer;padding:8px 10px;border-radius:7px;color:var(--muted);font-size:13px;display:flex;align-items:center;gap:9px;transition:background .15s,color .15s}
nav button:hover{background:var(--soft);color:var(--ink)}
nav button.active{background:#eef2ff;color:var(--accent);font-weight:600}
nav button i{width:15px;height:15px;display:inline-block;border:1.5px solid currentColor;border-radius:4px;opacity:.7}
.side-note{margin-top:auto;font-size:11px;color:var(--muted);border-top:1px solid var(--line);padding-top:12px;line-height:1.5}
main{min-width:0}
.topbar{height:52px;border-bottom:1px solid var(--line);background:rgba(255,255,255,.86);backdrop-filter:blur(8px);display:flex;align-items:center;justify-content:space-between;padding:0 26px;position:sticky;top:0;z-index:5}
.topbar h1{font-size:14px;margin:0;font-weight:600;letter-spacing:.1px}
.topbar .meta{font-size:11.5px;color:var(--muted);display:flex;gap:14px;align-items:center}
.dot{width:6px;height:6px;border-radius:50%;background:var(--accent2);display:inline-block;margin-right:5px}
.wrap{max-width:1180px;margin:0 auto;padding:26px}
.view{display:none}.view.active{display:block}
.page-title{font-size:20px;font-weight:650;margin:0 0 4px;letter-spacing:-.2px}
.page-sub{color:var(--muted);font-size:13px;margin:0 0 20px;max-width:760px}
.grid{display:grid;gap:16px}.g2{grid-template-columns:1.05fr .95fr}.g3{grid-template-columns:repeat(3,1fr)}.g4{grid-template-columns:repeat(4,1fr)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:18px}
.card h2{font-size:11px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);margin:0 0 12px;font-weight:650}
.card h3{font-size:14px;margin:0 0 8px;font-weight:600}
.metric b{display:block;font-size:24px;font-weight:650;letter-spacing:-.5px;margin:2px 0}
.metric span{font-size:11.5px;color:var(--muted)}
.metric small{display:block;font-size:10.5px;color:var(--muted);margin-top:6px}
label{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted);margin:14px 0 6px;font-weight:600}
select,textarea,button,input{font:inherit;color:var(--ink)}
select,textarea{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:7px;padding:9px 10px}
textarea{min-height:116px;resize:vertical;line-height:1.5}
button.primary{background:var(--accent);color:#fff;border:0;border-radius:7px;padding:9px 15px;font-weight:600;cursor:pointer}
button.primary:hover{background:#1e40af}button.primary:disabled{opacity:.55;cursor:wait}
button.ghost{background:var(--panel);border:1px solid var(--line);border-radius:7px;padding:9px 13px;cursor:pointer;color:var(--ink)}
button.ghost:hover{background:var(--soft)}
.row{display:flex;gap:9px;flex-wrap:wrap;align-items:center}
pre{white-space:pre-wrap;word-break:break-word;background:#fbfcfe;border:1px solid var(--line);border-radius:7px;padding:12px;max-height:330px;overflow:auto;font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#334155;margin:0}
.status{margin-top:12px;border:1px solid var(--line);border-radius:7px;padding:9px 11px;font-size:12.5px;color:var(--muted);background:#fbfcfe}
.ok{border-color:#99f6e4;background:#f0fdfa;color:#115e59}.warn{border-color:#fde68a;background:#fffbeb;color:#92400e}.bad{border-color:#fecaca;background:#fef2f2;color:#991b1b}
.answer{margin-top:12px;border:1px solid #99f6e4;background:#f0fdfa;border-radius:8px;padding:14px}
.answer b{font-size:26px;color:#0f766e;letter-spacing:-.5px}.answer span{font-size:12px;color:#115e59;display:block;margin-top:3px}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px}td:not(:first-child){text-align:right}
.bar{height:6px;background:#eef2f7;border-radius:99px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:var(--accent)}
.muted{color:var(--muted)}.small{font-size:11.5px}
.fig{width:100%;border:1px solid var(--line);border-radius:8px;background:#fff;display:block}
.figcap{font-size:11px;color:var(--muted);margin-top:7px;line-height:1.5}
.pill{display:inline-block;border:1px solid var(--line);background:var(--soft);border-radius:99px;padding:3px 9px;font-size:10.5px;color:var(--muted);margin:0 5px 5px 0}
.note{border-left:2px solid var(--accent);padding:2px 0 2px 10px;color:var(--muted);font-size:12px;margin:10px 0}
a.link{font-size:12px}
ul.clean{margin:8px 0 0;padding-left:18px;color:var(--muted);font-size:12.5px}ul.clean li{margin:4px 0}
footer{border-top:1px solid var(--line);margin-top:26px;padding-top:14px;color:var(--muted);font-size:11px}
@media(max-width:900px){.layout{grid-template-columns:1fr}aside{position:static;height:auto;flex-direction:row;flex-wrap:wrap;align-items:center;gap:8px;border-right:0;border-bottom:1px solid var(--line)}.brand{border:0;padding:0;margin-right:6px}.brand span{display:none}nav{flex-direction:row;flex-wrap:wrap}.side-note{display:none}.g2,.g3,.g4{grid-template-columns:1fr}.wrap{padding:18px}.topbar{padding:0 16px}.topbar .meta span:not(:last-child){display:none}}
</style></head><body><div class="layout">
<aside>
 <div class="brand"><div class="mark">B</div><div><b>BioHaloRa</b><span>computational biochemistry</span></div></div>
 <nav id="nav">
  <button data-view="overview" class="active"><i></i>Overview</button>
  <button data-view="workspace"><i></i>Scientific Workspace</button>
  <button data-view="performance"><i></i>Model Performance</button>
  <button data-view="findings"><i></i>Research Findings</button>
  <button data-view="datasets"><i></i>Dataset Explorer</button>
  <button data-view="repro"><i></i>Reproducibility</button>
 </nav>
 <div class="side-note">Verifier-first research prototype. Deterministic calculations are independent of any model output.</div>
</aside>
<main>
 <div class="topbar"><h1 id="crumb">Overview</h1><div class="meta"><span><span class="dot"></span>Independent verifier online</span><span>ft-hf Â· Qwen3-4B-Instruct-2507</span></div></div>
 <div class="wrap">

 <section id="view-overview" class="view active">
  <h2 class="page-title">Verifiable biochemical reasoning</h2>
  <p class="page-sub">BioHaloRa post-trains Qwen3-4B-Instruct-2507 with Halo 1.3.0 on synthetic biochemical problems whose targets are recomputed by an independent reference solver. This workspace separates deterministic verification from measured model behaviour.</p>
  <div class="grid g4">
   <div class="card metric"><span>Base accuracy</span><b>9.00%</b><small>frozen 100-item confirmatory set</small></div>
   <div class="card metric"><span>BioHaloRa-V2</span><b>10.33%</b><small>+1.33 points, not significant</small></div>
   <div class="card metric"><span>Reference solver</span><b>100%</b><small>20 development items; not model accuracy</small></div>
   <div class="card metric"><span>Peak GPU memory</span><b>9.65 GiB</b><small>one H200, LoRA SFT</small></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
   <div class="card"><h2>What is verified</h2>
    <p class="small" style="margin:0 0 8px">Each submitted problem is parsed into explicit parameters, recomputed by <code>biohalora.reference</code>, and compared with the answer. No reference value is retrieved from the benchmark.</p>
    <ul class="clean"><li>Five domains: acid-base, enzyme kinetics, metabolic stoichiometry, molecular formula, thermodynamics.</li><li>Units, equations and assumptions are shown with each trace.</li><li>Invalid-assumption cases abstain instead of returning a number.</li></ul>
   </div>
   <div class="card"><h2>Scope and honesty</h2>
    <p class="small" style="margin:0 0 8px">Results are synthetic educational calculations. The confirmatory improvement is small and not statistically significant. Model arithmetic remains weak.</p>
    <div class="note">This deployment serves the deterministic verifier only. No live model inference is available here; measured model results are cached on Model Performance.</div>
    <div class="row"><button class="primary" onclick="go('workspace')">Open workspace</button><button class="ghost" onclick="go('performance')">View results</button></div>
   </div>
  </div>
 </section>

 <section id="view-workspace" class="view">
  <h2 class="page-title">Scientific workspace</h2>
  <p class="page-sub">Select a domain, load its sample problem, and run an independent verification. The report contains the family, extracted parameters, assumptions and calculation result.</p>
  <div class="grid g2">
   <div class="card">
    <h2>Problem input</h2>
    <label for="domain">Scientific domain</label><select id="domain"></select>
    <label for="q">Problem statement</label><textarea id="q"></textarea>
    <div class="row" style="margin-top:12px"><button class="primary" id="run">Run Verification</button><button class="ghost" id="example">Load domain sample</button></div>
    <div id="status" class="status">Ready. Nothing is retrieved from the evaluation set.</div>
    <div id="answerBox" class="answer" style="display:none"><b id="answerValue"></b><span id="answerMeta"></span></div>
   </div>
   <div class="card">
    <h2>Verified calculation</h2>
    <h3 style="margin-bottom:4px">Extracted parameters</h3><pre id="params">Waiting for input.</pre>
    <h3 style="margin-top:14px;margin-bottom:4px">Assumptions</h3><pre id="assumptions">Explicit user parameters only.</pre>
    <h3 style="margin-top:14px;margin-bottom:4px">Calculation trace</h3><pre id="trace">Waiting for input.</pre>
    <div class="row" style="margin-top:12px"><button class="ghost" id="download">Download scientific report</button></div>
   </div>
  </div>
  <div class="card" style="margin-top:16px"><h2>Model output â€” separated from verification</h2>
   <p class="small muted" style="margin:0">Model inference is not served in this deployment. Measured base and BioHaloRa-V2 outputs are summarized on Model Performance; they are never mixed into the verified calculation above.</p>
  </div>
 </section>

 <section id="view-performance" class="view">
  <h2 class="page-title">Model performance</h2>
  <p class="page-sub">Cached measurements from the frozen confirmatory evaluation. Three seeds are inference seeds on one adapter, not independent training replicas.</p>
  <div class="grid g3">
   <div class="card metric"><span>Base</span><b>9.00%</b><small>100-item confirmatory set</small></div>
   <div class="card metric"><span>BioHaloRa-V2</span><b>10.33%</b><small>delta +1.33 points</small></div>
   <div class="card metric"><span>Uncertainty</span><b>SD 2.52</b><small>per-seed range âˆ’1.0 to +4.0</small></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
   <div class="card"><h2>Base versus V2</h2><div id="perfTable">Loading measured resultsâ€¦</div></div>
   <div class="card"><h2>Domain accuracy (V2)</h2>
    <table><tr><th>Domain</th><th>Accuracy</th></tr><tr><td>Acid-base</td><td>0%</td></tr><tr><td>Enzyme kinetics</td><td>0%</td></tr><tr><td>Metabolic stoichiometry</td><td>30%</td></tr><tr><td>Molecular formula</td><td>5%</td></tr><tr><td>Thermodynamics</td><td>25%</td></tr></table>
    <p class="figcap">Domain rates as reported for the confirmatory adapter. Base per-domain rates were not published as a paired table, so they are not shown here.</p>
   </div>
  </div>
  <div class="grid g2" style="margin-top:16px">
   <div class="card"><h2>Training loss curve</h2><img class="fig" src="figures/phase5_learning_curves.png" alt="Training loss and learning curves"><p class="figcap">Recorded LoRA SFT loss for pipeline-007; final training loss 0.3706.</p></div>
   <div class="card"><h2>GPU resource efficiency</h2><img class="fig" src="figures/phase5_gpu_efficiency.png" alt="GPU resource efficiency"><p class="figcap">Peak training memory 9.65 GiB on one H200; 3.31 GPU hours used overall.</p></div>
  </div>
 </section>

 <section id="view-findings" class="view">
  <h2 class="page-title">Research findings</h2>
  <p class="page-sub">Measured failure analysis and exploratory findings. Negative results are preserved rather than removed.</p>
  <div class="grid g2">
   <div class="card"><h2>Failure modes</h2><img class="fig" src="figures/phase5_failure_modes.png" alt="Failure mode breakdown"><p class="figcap">Frozen challenge and regression failures grouped by cause. Numerical arithmetic and invalid-assumption detection dominate.</p></div>
   <div class="card"><h2>Numeric error distribution</h2><img class="fig" src="figures/phase5_numeric_error.png" alt="Numeric error distribution"><p class="figcap">Relative error on answered numerical items; the verifier is reliable where the model is not.</p></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
   <div class="card"><h2>Domain heatmap</h2><img class="fig" src="figures/phase5_domain_heatmap.png" alt="Domain performance heatmap"><p class="figcap">Per-domain accuracy across evaluated models and sets.</p></div>
   <div class="card"><h2>Interpretation</h2>
    <ul class="clean">
     <li>Confirmatory delta is +1.33 points (SD 2.52); no significance claim.</li>
     <li>V2 does not improve the frozen scientific holdout (8.00% vs 8.00%).</li>
     <li>General reasoning improved on an exploratory set (2.00% to 22.67%).</li>
     <li>Tool-assisted 100% reflects the deterministic parser and solver on 20 development items, not the language model.</li>
     <li>The Nebius teacher pilot timed out and produced no accepted trajectories; reported as a negative finding.</li>
    </ul>
   </div>
  </div>
 </section>

 <section id="view-datasets" class="view">
  <h2 class="page-title">Dataset explorer</h2>
  <p class="page-sub">Public training and evaluation data. The confirmatory set was frozen before the V2 confirmatory evaluation.</p>
  <div class="grid g3">
   <div class="card"><h2>Training</h2><b style="font-size:20px">2,000</b><p class="small muted">Verified synthetic targets, five families. Every target accepted by the independent solver with unit and tolerance agreement.</p><a class="link" href="https://huggingface.co/datasets/Eterniti/BioHaloRa-training" target="_blank" rel="noopener">Eterniti/BioHaloRa-training</a></div>
   <div class="card"><h2>Confirmatory</h2><b style="font-size:20px">100</b><p class="small muted">Frozen evaluation items with reference answers, prompts and preregistration.</p><a class="link" href="https://huggingface.co/datasets/Eterniti/BioHaloRa-confirmatory" target="_blank" rel="noopener">Eterniti/BioHaloRa-confirmatory</a></div>
   <div class="card"><h2>Development sample</h2><b style="font-size:20px">20</b><p class="small muted">Independent sample used for tool-assisted evaluation. This is the source of the 100% solver result.</p><span class="pill">not training data</span></div>
  </div>
  <div class="card" style="margin-top:16px"><h2>Confirmatory item preview</h2><div id="datasetPreview" class="small muted">Loadingâ€¦</div></div>
 </section>

 <section id="view-repro" class="view">
  <h2 class="page-title">Reproducibility</h2>
  <p class="page-sub">Public identifiers, provenance and the commands used to regenerate the reported numbers.</p>
  <div class="grid g2">
   <div class="card"><h2>Environment</h2>
    <table><tr><th>Component</th><th>Value</th></tr><tr><td>Base model</td><td>Qwen/Qwen3-4B-Instruct-2507</td></tr><tr><td>Revision</td><td>cdbee75f</td></tr><tr><td>Framework</td><td>Halo 1.3.0</td></tr><tr><td>Adapter</td><td>LoRA r=64, alpha=128</td></tr><tr><td>Seed</td><td>20261202</td></tr><tr><td>Hardware</td><td>1Ã— H200</td></tr></table>
   </div>
   <div class="card"><h2>Commands</h2>
    <pre>BIOHALORA_ADAPTER=path/to/adapter \
  bash competition/eval_confirmatory.sh

bash competition/reproduce.sh</pre>
    <p class="figcap">The full rerun requires GPU inference. The Space itself serves deterministic verification only.</p>
   </div>
  </div>
  <div class="grid g2" style="margin-top:16px">
   <div class="card"><h2>Public artifacts</h2>
    <ul class="clean">
     <li><a class="link" href="https://huggingface.co/Eterniti/BioHaloRa-V2">Adapter â€” BioHaloRa-V2</a></li>
     <li><a class="link" href="https://huggingface.co/datasets/Eterniti/BioHaloRa-training">Training dataset</a></li>
     <li><a class="link" href="https://huggingface.co/datasets/Eterniti/BioHaloRa-confirmatory">Confirmatory dataset</a></li>
     <li><a class="link" href="https://github.com/DataGuy-Eterniti/halo">Code â€” public Halo fork</a></li>
    </ul>
   </div>
   <div class="card"><h2>Provenance and limitations</h2>
    <ul class="clean"><li>Confirmatory predictions and summaries are committed under <code>research/</code> with SHA-256 checksums.</li><li>Adapter bytes are published with a recorded checksum; optimizer states are excluded.</li><li>Synthetic templates do not establish clinical or laboratory accuracy.</li><li>Three seeds are inference seeds, not independent training replicas.</li></ul>
   </div>
  </div>
 </section>

 <footer>BioHaloRa Â· White Circle Halo Competition Â· team lead @DataGuy-Eterniti. Research and education only; not for clinical or laboratory decisions.</footer>
 </div>
</main></div>
<script>
const DOMAINS = __DOMAINS__;
const $ = id => document.getElementById(id);
const views = ['overview','workspace','performance','findings','datasets','repro'];
const titles = {overview:'Overview',workspace:'Scientific Workspace',performance:'Model Performance',findings:'Research Findings',datasets:'Dataset Explorer',repro:'Reproducibility'};
function go(v){ if(!views.includes(v)) v='overview'; views.forEach(x=>$('view-'+x).classList.toggle('active',x===v)); document.querySelectorAll('#nav button').forEach(b=>b.classList.toggle('active',b.dataset.view===v)); $('crumb').textContent=titles[v]; if(location.hash!=='#'+v) history.replaceState(null,'','#'+v); window.scrollTo({top:0,behavior:'smooth'}); }
document.querySelectorAll('#nav button').forEach(b=>b.onclick=()=>go(b.dataset.view));
if(location.hash) go(location.hash.slice(1));
const sel = $('domain');
Object.entries(DOMAINS).forEach(([k,v])=>{ const o=document.createElement('option'); o.value=k; o.textContent=v.label; sel.appendChild(o); });
function loadSample(){ const d=DOMAINS[sel.value]; $('q').value=d.sample; $('status').className='status'; $('status').textContent=d.note+' Ready.'; $('answerBox').style.display='none'; $('params').textContent='Waiting for input.'; $('trace').textContent='Waiting for input.'; $('assumptions').textContent='Explicit user parameters only.'; window.lastReport=null; }
sel.onchange=loadSample; $('example').onclick=loadSample; loadSample();
$('run').onclick=async()=>{
 $('run').disabled=true; $('status').className='status'; $('status').textContent='Extracting parameters and recomputing independentlyâ€¦';
 try{
  const res=await fetch('/api/solve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:$('q').value,domain:sel.value})});
  const d=await res.json(); if(!res.ok) throw new Error(d.error||'request failed');
  $('params').textContent=JSON.stringify({family:d.family,extraction:d.extraction,parameters:d.parameters},null,2);
  $('assumptions').textContent=(d.assumptions||'')+'\n\nDomain: '+sel.value+'\nLimitations: synthetic template problems; no clinical or laboratory claim.';
  $('trace').textContent=JSON.stringify({independent_answer:d.answer,verification:d.verification},null,2);
  const invalid=d.answer&&d.answer.status==='invalid';
  if(invalid){ $('status').className='status warn'; $('status').textContent='Invalid-assumption decision: '+(d.answer.reason||'abstained'); $('answerBox').style.display='none'; }
  else { $('status').className='status ok'; $('status').textContent='Verified â€” independently computed by biohalora.reference.'; $('answerBox').style.display='block'; const val=(d.answer&&d.answer.value!==undefined)?d.answer.value:JSON.stringify(d.answer); const unit=(d.answer&&d.answer.unit)||''; $('answerValue').textContent=val+' '+unit; $('answerMeta').textContent=(d.family||'')+' Â· '+(d.answer&&d.answer.unit?'value with units':'reported result'); }
  window.lastReport=d;
 }catch(e){ $('status').className='status bad'; $('status').textContent='Verification stopped: '+e.message; }
 finally{ $('run').disabled=false; }
};
$('download').onclick=()=>{ const r=window.lastReport||{status:'no_report',created:new Date().toISOString()}; const blob=new Blob([JSON.stringify(r,null,2)],{type:'application/json'}); const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='biohalora-report.json'; a.click(); URL.revokeObjectURL(a.href); };
fetch('/api/results').then(r=>r.json()).then(d=>{
 let h='<table><tr><th>Dataset</th><th>Base</th><th>V1</th><th>V2</th></tr>';
 d.table.forEach(r=>{ h+='<tr><td>'+r.dataset+'</td><td>'+(r.base*100).toFixed(2)+'%</td><td>'+(r.v1*100).toFixed(2)+'%</td><td>'+(r.v2*100).toFixed(2)+'%</td></tr>'; });
 h+='</table>';
 if(d.confirmatory){ h+='<p class="figcap">Confirmatory: base '+(d.confirmatory.base*100).toFixed(2)+'% versus V2 '+(d.confirmatory.v2*100).toFixed(2)+'% (delta '+(d.confirmatory.delta*100).toFixed(2)+' points; SD '+(d.confirmatory.sd*100).toFixed(2)+'). Not a significance claim.</p>'; }
 if(d.tools){ h+='<p class="figcap">Tool-assisted: deterministic solver '+(d.tools.solver*100).toFixed(0)+'% and V2+tools '+(d.tools.system*100).toFixed(0)+'% on '+d.tools.items+' development items. Standalone V2 '+(d.tools.v2*100).toFixed(2)+'%. This is not model accuracy.</p>'; }
 $('perfTable').innerHTML=h;
}).catch(()=>{ $('perfTable').textContent='Measured results unavailable.'; });
fetch('/api/dataset').then(r=>r.json()).then(d=>{
 if(!d.items||!d.items.length){ $('datasetPreview').textContent='Preview unavailable.'; return; }
 let h='<table><tr><th>#</th><th>Domain</th><th>Problem (truncated)</th></tr>';
 d.items.forEach((it,i)=>{ h+='<tr><td>'+(i+1)+'</td><td>'+(it.domain||'')+'</td><td style="text-align:left">'+(it.question||'').slice(0,140)+'</td></tr>'; });
 $('datasetPreview').innerHTML=h+'</table>';
}).catch(()=>{ $('datasetPreview').textContent='Preview unavailable.'; });
</script></body></html>"""


def _read(path, default=None):
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return default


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


def dataset_preview(limit=6):
    items = []
    path = ROOT / "research/confirmatory-20261207/eval.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if len(items) >= limit:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            items.append({"domain": row.get("domain") or row.get("family") or "",
                          "question": str(row.get("question") or row.get("prompt") or "")})
    return {"items": items}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/api/results":
            self._send(200, json.dumps(results()))
        elif route == "/api/dataset":
            self._send(200, json.dumps(dataset_preview()))
        elif route.startswith("/figures/"):
            name = os.path.basename(route)
            asset = ROOT / "research/figures" / name
            if asset.is_file() and asset.suffix.lower() in (".png", ".svg", ".jpg", ".jpeg", ".webp"):
                mime = {".png": "image/png", ".svg": "image/svg+xml", ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(asset.suffix.lower(), "application/octet-stream")
                self._send(200, asset.read_bytes(), mime)
            else:
                self._send(404, json.dumps({"error": "not found"}))
        elif route in ("/", "/index.html"):
            self._send(200, PAGE.replace("__DOMAINS__", json.dumps(DOMAINS)), "text/html; charset=utf-8")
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
    sys.stdout.write(f"BioHaloRa demo listening on http://0.0.0.0:{port}\n")
    sys.stdout.flush()
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
