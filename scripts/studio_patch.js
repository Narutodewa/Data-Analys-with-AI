/* ===== Tambahan khusus versi server (disisipkan oleh scripts/build_studio.py) ===== */
const api=async(path,body,opt={})=>{const r=await fetch(path,{method:body===undefined?"GET":"POST",headers:body instanceof FormData||body===undefined?{}:{"Content-Type":"application/json"},body:body===undefined?undefined:(body instanceof FormData?body:JSON.stringify(body))});
  let j=null;try{j=await r.json()}catch{}
  if(!r.ok)throw new Error((j&&(j.detail||j.error||j.message))||("Server menjawab "+r.status));return j};
const payloadDs=d=>({name:d.name,cols:d.cols,rows:d.rows,kind:d.kind||"table"});
function aiChip(){const a=SERVER.ai;
  $("#aichip").innerHTML=SERVER.ok?(a&&a.enabled?`AI: <b>${esc(a.model)}</b> (${esc(a.provider)}) · <a href="#" id="aicfg">⚙ ubah</a>`:`AI: <b>belum diatur</b> · <a href="#" id="aicfg">⚙ atur LLM</a>`):"AI: mode heuristik offline";
  const l=$("#aicfg");if(l)l.onclick=e=>{e.preventDefault();aiDialog()}}
async function refreshAI(){try{SERVER.ai=await api("/api/ai/status");SERVER.ok=true;
  sampleFn=SERVER.ai.enabled?(async(prompt)=>{const r=await api("/api/llm",{prompt});return{text:r.text}}):null}catch{SERVER.ok=false;sampleFn=null}
  side();const d=ds();if(d){const n=$("#asknote");if(n)n.textContent=askNote()}}
function aiDialog(){const g=$("#dlg"),a=SERVER.ai||{};
  const PRE={anthropic:{m:"claude-sonnet-5-5",u:""},groq:{m:"openai/gpt-oss-120b",u:"https://api.groq.com/openai/v1"},openai:{m:"gpt-4o-mini",u:"https://api.openai.com/v1"},ollama:{m:"llama3.1",u:"http://localhost:11434/v1"}};
  const F="display:flex;flex-direction:column;gap:4px;margin:0 0 12px;font-size:13px";const I="width:100%;box-sizing:border-box";
  g.innerHTML=`<div style="min-width:min(420px,86vw)"><h3 style="margin-top:0">Pengaturan LLM</h3><p class="muted" style="margin-top:0">Hanya untuk menjelaskan dan merencanakan; semua angka tetap dihitung mesin statistik/ML. Key disimpan di memori server (hilang saat server dimatikan). Untuk permanen, pakai file <code>.env</code>.</p>
  <label style="${F}">Penyedia<select id="ac-p" style="${I}"><option value="anthropic">Anthropic (Claude)</option><option value="groq">Groq</option><option value="openai">OpenAI</option><option value="ollama">Ollama / LM Studio (lokal)</option></select></label>
  <label style="${F}">Model<input id="ac-m" style="${I}"></label>
  <label style="${F}" id="ac-ul">Base URL<input id="ac-u" style="${I}"></label>
  <label style="${F}">API key<input id="ac-k" type="password" autocomplete="off" style="${I}" placeholder="${a.enabled?"kosongkan jika tidak diubah":"tempel key di sini"}"></label>
  <div class="row" style="justify-content:flex-end"><button id="ac-x">Batal</button><button class="primary" id="ac-s">Simpan</button></div></div>`;
  const cur=a.provider==="openai"?(/groq/.test(a.base_url||"")?"groq":/11434|localhost/.test(a.base_url||"")?"ollama":"openai"):"anthropic";
  const fill=k=>{$("#ac-m").value=PRE[k].m;$("#ac-u").value=PRE[k].u;$("#ac-ul").style.display=k==="anthropic"?"none":"flex"};
  g.showModal();$("#ac-p").value=cur;fill(cur);if(a.model&&a.enabled){$("#ac-m").value=a.model;if(a.base_url&&cur!=="anthropic")$("#ac-u").value=a.base_url}
  $("#ac-p").onchange=e=>fill(e.target.value);$("#ac-x").onclick=()=>g.close();
  $("#ac-s").onclick=async()=>{const k=$("#ac-p").value,b={provider:k==="anthropic"?"anthropic":"openai",model:$("#ac-m").value.trim()};const u=$("#ac-u").value.trim(),key=$("#ac-k").value.trim();if(k!=="anthropic"&&u)b.base_url=u;if(key)b.api_key=key;
    if(!a.enabled&&!key&&k!=="ollama")return toast("Isi API key dulu.",true);
    try{await api("/api/ai/config",b);g.close();await refreshAI();toast(SERVER.ai&&SERVER.ai.enabled?"AI aktif: "+SERVER.ai.model:"Tersimpan, tetapi key belum terbaca",!(SERVER.ai&&SERVER.ai.enabled))}catch(e){toast(e.message,true)}}}
saveFn={save:async({filename,data})=>{const u=URL.createObjectURL(new Blob([data],{type:"text/plain;charset=utf-8"})),a=document.createElement("a");a.href=u;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),2000)}};

/* ---- baca format yang tidak bisa dibaca browser lewat server ---- */
async function serverIngest(files){const fd=new FormData();files.forEach(f=>fd.append("files",f,f.webkitRelativePath||f.name));
  const r=await api("/api/ingest/inline",fd);(r.errors||[]).forEach(e=>toast(`${e.file}: ${e.error}`,true));
  return (r.datasets||[]).map(x=>{const s=mk(x.name,{cols:x.cols,rows:x.rows,schema:(x.meta||{}).schema},x.kind||"table",{note:(x.meta||{}).note||(x.truncated?"Hanya 200.000 baris pertama yang dimuat.":"")});return s})}

/* ---- tab Analitik ML (server) ---- */
const ML_SKIP=new Set(["images_dup","embed_images"]);
async function vMLX(d){
  V().innerHTML=`<div class="card"><h3>Analitik ML (server)</h3><p class="muted" style="margin-top:0">Mesin statistik dan machine learning Python (scikit-learn, scipy, statsmodels). Hasil dihitung di server lokal; AI/LLM tidak menghitung apa pun. Data dikirim ke server yang sedang kamu jalankan sendiri, bukan ke pihak lain.</p><div id="mlx-body"><p class="muted">Memuat…</p></div></div>`;
  const body=$("#mlx-body");
  if(!SERVER.ok){body.innerHTML='<p class="muted">Server Python tidak terhubung. Buka aplikasi lewat <code>python run.py</code> agar tab ini aktif.</p>';return}
  try{if(!SERVER.engines.length)SERVER.engines=(await api("/api/ml/catalog")).engines.filter(e=>!ML_SKIP.has(e.id))}catch(e){body.innerHTML=`<p class="muted">${esc(e.message)}</p>`;return}
  const E=SERVER.engines;body.innerHTML=`<label>Pilih analisis<select id="mx-e">${E.map(e=>`<option value="${e.id}" ${e.available===false?"disabled":""}>${esc(e.title)}${e.available===false?" (butuh paket tambahan)":""}</option>`).join("")}</select></label><p class="muted" id="mx-desc"></p><div id="mx-par" class="row" style="flex-wrap:wrap;align-items:flex-end"></div><div class="row"><button class="primary" id="mx-run">Jalankan</button></div><div id="mx-out"></div>`;
  const numCols=d.cols.filter(c=>colInfo(d,c).kind==="numeric"),dateCols=d.cols.filter(c=>colInfo(d,c).kind==="date"||colInfo(d,c).kind==="datetime"),txtCols=d.cols.filter(c=>["text","categorical"].includes(colInfo(d,c).kind));
  const colsFor=t=>{const k=(t.split(":")[1]||"any");return k==="numeric"?numCols:k==="datetime"?(dateCols.length?dateCols:d.cols):k==="text"?(txtCols.length?txtCols:d.cols):d.cols};
  let cur=null;const params=()=>{const p={};(cur.params||[]).forEach(q=>{const el=$("#mp-"+q.name);if(!el)return;let v;
      if(q.type.startsWith("columns:"))v=[...el.selectedOptions].map(o=>o.value);else if(q.type==="number")v=el.value===""?null:+el.value;else if(q.type==="bool")v=el.checked;else v=el.value;
      if(v===null||v===""||(Array.isArray(v)&&!v.length))return;p[q.name]=v});return p};
  const pick=()=>{cur=E.find(e=>e.id===$("#mx-e").value);$("#mx-desc").textContent=cur.desc;
    $("#mx-par").innerHTML=(cur.params||[]).map(q=>{const lb=esc(q.label||q.name)+(q.required?" *":"");
      if(q.type.startsWith("column:"))return`<label>${lb}<select id="mp-${q.name}">${q.required?"":'<option value="">—</option>'}${colsFor(q.type).map(c=>`<option>${esc(c)}</option>`).join("")}</select></label>`;
      if(q.type.startsWith("columns:"))return`<label>${lb}<select id="mp-${q.name}" multiple size="4">${colsFor(q.type).map(c=>`<option>${esc(c)}</option>`).join("")}</select></label>`;
      if(q.type==="select")return`<label>${lb}<select id="mp-${q.name}">${q.options.map(o=>`<option ${o===q.default?"selected":""}>${esc(o)}</option>`).join("")}</select></label>`;
      if(q.type==="number")return`<label>${lb}<input id="mp-${q.name}" type="number" step="any" value="${q.default??""}"></label>`;
      if(q.type==="bool")return`<label><input id="mp-${q.name}" type="checkbox" ${q.default?"checked":""}> ${lb}</label>`;
      return`<label style="flex:1 1 100%">${lb}<textarea id="mp-${q.name}" rows="3">${q.name==="sql"?"SELECT * FROM "+esc(d.name.replace(/\W+/g,"_"))+" LIMIT 10":""}</textarea></label>`}).join("");$("#mx-out").innerHTML=""};
  $("#mx-e").onchange=pick;pick();
  const run=async(extra={})=>{const out=$("#mx-out");out.innerHTML='<p class="muted">Menghitung…</p>';
    const others=D.list.filter(x=>x.id!==d.id&&x.kind==="table").map(payloadDs),p={...params(),...extra};
    try{const res=await api("/api/ml/inline",{engine:cur.id,dataset:payloadDs(d),others,params:p});return res}catch(e){out.innerHTML=`<p class="muted">Gagal: ${esc(e.message)}</p>`;return null}};
  $("#mx-run").onclick=async()=>{const p=params(),res=await run();if(!res)return;showRes(d,cur,p,res)};
}
function showRes(d,eng,p,res){const out=$("#mx-out");
  const tb=(res.tables||[]).map(t=>`<h4>${esc(t.title)}${t.total>t.rows.length?` <small class="muted">(${t.rows.length} dari ${t.total})</small>`:""}</h4><div class="tw"><table><thead><tr>${t.columns.map(c=>`<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${t.rows.map(r=>`<tr>${r.map(v=>`<td>${v===null?"":esc(typeof v==="number"?fmt(v):v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`).join("");
  out.innerHTML=`<h4>${esc(res.title)}</h4><p class="muted">${esc(res.method)}</p><p>${esc(res.summary)}</p>${(res.warnings||[]).map(w=>`<p class="muted">⚠ ${esc(w)}</p>`).join("")}${(res.charts||[]).map((c,i)=>`<div class="card"><div id="mxc${i}" style="min-height:340px"></div><div class="row"><button data-pin="${i}">📌 Simpan ke Cerita</button></div></div>`).join("")}${tb}${(res.assumptions||[]).length?`<details><summary>Asumsi dan batasan</summary><ul>${res.assumptions.map(a=>`<li>${esc(a)}</li>`).join("")}</ul></details>`:""}<div class="row" id="mx-act" style="margin-top:10px;flex-wrap:wrap"></div>${sampleFn?'<div class="row"><button id="mx-ai">Minta AI menjelaskan hasil ini</button></div><div id="mx-aio"></div>':""}`;
  (res.charts||[]).forEach((c,i)=>{const f=c.figure||c,box=$("#mxc"+i);setTimeout(()=>{if(!window.Plotly){box.innerHTML='<p class="muted">Pustaka grafik belum termuat.</p>';return}Plotly.newPlot(box,f.data,{...f.layout,autosize:true},{responsive:true,displaylogo:false})},30)});
  out.querySelectorAll("[data-pin]").forEach(b=>b.onclick=()=>{const c=res.charts[+b.dataset.pin],f=c.figure||c;pinFig(d,{title:c.title||res.title,data:f.data,layout:f.layout},res.summary)});
  const act=$("#mx-act");
  (res.actions||[]).forEach(a=>{const b=document.createElement("button");b.textContent=a.label;b.onclick=()=>doAction(d,eng,p,a,b);act.append(b)});
  const ai=$("#mx-ai");if(ai)aiBtn(ai,$("#mx-aio"),()=>`Hasil analisis "${res.title}" (metode: ${res.method}) pada dataset ${d.name}.\nRingkasan: ${res.summary}\nPeringatan: ${(res.warnings||[]).join("; ")||"-"}\nAsumsi: ${(res.assumptions||[]).join("; ")}\nTabel: ${JSON.stringify((res.tables||[]).slice(0,2).map(t=>({t:t.title,c:t.columns,r:t.rows.slice(0,8)})))}`)}
async function doAction(d,eng,p,a,btn){btn.disabled=true;
  try{
    if(a.type==="delete_rows"){const s=new Set(a.rows.map(String));snap(d,a.label);d.rows=d.rows.filter(r=>!s.has(String(r._id)));toast(`${s.size} baris dihapus (bisa diurungkan)`);return render()}
    if(a.type==="fill_values"){snap(d,a.label);let n=0;d.rows.forEach(r=>{const v=a.values[String(r._id)];if(v!==undefined){r[a.column]=v;n++}});toast(`${n} sel diisi (bisa diurungkan)`);return render()}
    if(a.type==="rename_values"){snap(d,a.label);let n=0;d.rows.forEach(r=>{const v=r[a.column];if(v!==null&&v!==undefined&&Object.prototype.hasOwnProperty.call(a.mapping,String(v))){r[a.column]=a.mapping[String(v)];n++}});toast(`${n} sel diseragamkan (bisa diurungkan)`);return render()}
    if(a.type==="add_column"){const res=await api("/api/ml/inline",{engine:eng.id,dataset:payloadDs(d),params:{...p,...(a.params||{})}});const lab=res.labels||{};addMlCol(d,"segmen",d.rows.map(r=>lab[String(r._id)]??null),a.label);return}
    if(a.type==="merge"){const L=D.list.find(x=>x.name===a.left_name)||d,R=D.list.find(x=>x.name===a.right_name&&x!==L);if(!R)throw new Error("Dataset pasangan tidak ditemukan.");
      const r=await api("/api/merge/inline",{left:payloadDs(L),right:payloadDs(R),left_on:a.left_on,right_on:a.right_on,how:a.how||"left"});
      const s=mk(`${L.name} + ${R.name}`,{cols:r.cols,rows:r.rows});addSets([s]);return}
    toast("Aksi ini belum didukung di tampilan ini: "+a.type,true)
  }catch(e){toast(e.message,true)}finally{btn.disabled=false}}
