let MODE = "session";
let RUN_ID = null;
let PIPE_ID = null;

let POS_POINTS = [];
let NEG_POINTS = [];

let LAST_RESULT = null;
let PIPE_REVIEW = null;

const DEFAULT_LABEL = "object";
const DEFAULT_CATEGORY = "thing";

const baseImg = document.getElementById("baseImg");
const maskImg = document.getElementById("maskImg");
const paintCanvas = document.getElementById("paintCanvas");
const runIdSpan = document.getElementById("runId");

const leftPanel = document.querySelector("body > div");
const uploadRow = document.createElement("div");
uploadRow.style.marginTop = "8px";
uploadRow.innerHTML = `
  <hr style="margin:10px 0; opacity:0.35;" />
  <div style="font-weight:600;">Object Selection Tool</div>

  <div style="margin-top:8px;">
    Model:
    <select id="modelType">
    </select>
    Close k: <input id="closeK" type="number" value="3" style="width:60px"/>
    iters: <input id="closeIters" type="number" value="1" style="width:60px"/>
  </div>

    <div style="margin-top:6px; font-size:12px; opacity:0.8;">
    close_k: Strength of mask cleanup. Higher values fill gaps and smooth edges.<br/>
    Iters: Number of cleanup passes applied to the mask.<br/>
  </div>

  <div style="margin-top:8px;">
    <button id="clearNegBtn">Clear negative points</button>
    <button id="clearPosBtn">Clear positive points</button>
    <span id="ptInfo" style="margin-left:8px;"></span>
  </div>

  <div style="margin-top:8px;">
    Candidates:
    <select id="candSel"></select>
    <button id="saveBtn">Save selection</button>
    <button id="doneBtn" style="display:none;">No more objects</button>
  </div>

  <div style="margin-top:6px; font-size:12px; opacity:0.8;">
    Normal Click = run SAM (main positive).<br/>
    Ctrl/Alt+Click = add extra positive point (store).<br/>
    Shift+Click = add negative point (store).
  </div>

  <hr style="margin:10px 0; opacity:0.35;" />

  <div style="margin-top:12px;">
    <div style="font-weight:600;">Mask edit (paint)</div>
    <label><input type="checkbox" id="editToggle"/> Enable drawing</label>
    <div style="margin-top:6px;">
      Mode:
      <select id="editMode">
        <option value="add">Add</option>
        <option value="erase">Erase</option>
      </select>
      Brush:
      <input id="brushSize" type="range" min="2" max="80" value="20"/>
      <span id="brushVal">20</span>
    </div>
    <div style="margin-top:6px;">
      <button id="applyEditsBtn">Apply edits</button>
      <button id="clearEditsBtn">Clear edits</button>
      <button id="commitMaskBtn">Commit edited mask</button>
    </div>
  </div>

  <hr style="margin:10px 0; opacity:0.35;" />

  <div style="margin-top:8px;">
    run_root:
    <input id="pipeRoot" placeholder="G:\\Masters Project Folder\\Runs\\<run>__<cfg>__inpaint" size="55"/>
  </div>

  <div style="margin-top:8px;">
    step:
    <input id="pipeStep" type="number" value="1" style="width:60px"/>
    <button id="attachBtn">Attach</button>
    <button id="detachBtn">Detach</button>
  </div>

    <div style="margin-top:6px; font-size:12px; opacity:0.8;">
    Please Note: 
    At this stage step attachement is for visualisation purposes only.<br/>
    Please restart the pipeline with the --step-from tag used to reset from a particular step.
  </div>
`;
if (leftPanel) leftPanel.appendChild(uploadRow);

const modelType = document.getElementById("modelType");
const closeK = document.getElementById("closeK");
const closeIters = document.getElementById("closeIters");
const ptInfo = document.getElementById("ptInfo");
const clearNegBtn = document.getElementById("clearNegBtn");
const clearPosBtn = document.getElementById("clearPosBtn");
const candSel = document.getElementById("candSel");
const saveBtn = document.getElementById("saveBtn");
const doneBtn = document.getElementById("doneBtn");
const pipeRoot = document.getElementById("pipeRoot");
const pipeStep = document.getElementById("pipeStep");
const attachBtn = document.getElementById("attachBtn");
const detachBtn = document.getElementById("detachBtn");

const editToggle = document.getElementById("editToggle");
const editMode = document.getElementById("editMode");
const brushSize = document.getElementById("brushSize");
const brushVal = document.getElementById("brushVal");
const applyEditsBtn = document.getElementById("applyEditsBtn");
const clearEditsBtn = document.getElementById("clearEditsBtn");
const commitMaskBtn = document.getElementById("commitMaskBtn");

const samCkpt = document.getElementById("samCkpt");

function setPtInfo() {
  if (!ptInfo) return;
  ptInfo.textContent = `Pos: ${POS_POINTS.length}  Neg: ${NEG_POINTS.length}`;
}
setPtInfo();

function setMode(newMode) {
  MODE = newMode;
  if (doneBtn) doneBtn.style.display = MODE === "pipeline" ? "inline-block" : "none";
}

function getQueryParams() {
  const p = new URLSearchParams(window.location.search);
  return { run_root: p.get("run_root") || "", step: p.get("step") || "" };
}

function getClickUVOnImg(ev) {
  const rect = baseImg.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;
  const u = Math.round(x * (baseImg.naturalWidth / rect.width));
  const v = Math.round(y * (baseImg.naturalHeight / rect.height));
  return { u, v };
}

function buildCandidatesDropdownFromResult(result) {
  if (!candSel) return;
  candSel.innerHTML = "";

  if (MODE === "pipeline" && PIPE_REVIEW?.proposed_mask_url) {
    const opt0 = document.createElement("option");
    opt0.value = "-1";
    opt0.textContent = "(proposed)";
    candSel.appendChild(opt0);
  }

  (result.candidates || []).forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    const r = (c.rank?.toFixed?.(2) ?? c.rank);
    opt.textContent = `cand_${String(idx).padStart(2, "0")} rank=${r}`;
    candSel.appendChild(opt);
  });

  if ((result.candidates || []).length > 0) {
    candSel.value = "0";
    setCandidate(0);
  }
}

function setCandidate(i) {
  if (!maskImg) return;

  if (i === -1) {
    if (MODE === "pipeline" && PIPE_REVIEW?.proposed_mask_url) {
      maskImg.src = PIPE_REVIEW.proposed_mask_url + "?t=" + Date.now();
    }
    return;
  }

  if (!LAST_RESULT || !LAST_RESULT.candidates || LAST_RESULT.candidates.length === 0) return;
  const c = LAST_RESULT.candidates[i];
  if (!c) return;

  maskImg.src = c.mask_url + "?t=" + Date.now();
}

async function apiAttachPipeline() {
  const rr = pipeRoot.value.trim();
  const step = parseInt(pipeStep.value || "1", 10);

  if (!rr) {
    alert("Enter run_root");
    return;
  }

  const resp = await fetch("/attach_pipeline", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ run_root: rr, step })
  });

  if (!resp.ok) {
    alert("Attach failed: " + await resp.text());
    return;
  }

  const data = await resp.json();
  MODE = "pipeline";
  PIPE_ID = data.pipe_id;
  RUN_ID = null;
  PIPE_REVIEW = data.review;

  if (runIdSpan) runIdSpan.textContent = PIPE_ID + " (pipeline)";
  if (baseImg) baseImg.src = (PIPE_REVIEW.image_url || "") + "?t=" + Date.now();
  if (maskImg) {
    maskImg.src = PIPE_REVIEW.proposed_mask_url ? PIPE_REVIEW.proposed_mask_url + "?t=" + Date.now() : "";
  }

  LAST_RESULT = null;
  POS_POINTS = [];
  NEG_POINTS = [];
  setPtInfo();
  clearPaint();

  if (candSel) {
    candSel.innerHTML = "";
    if (PIPE_REVIEW.proposed_mask_url) {
      const opt0 = document.createElement("option");
      opt0.value = "-1";
      opt0.textContent = "(proposed)";
      candSel.appendChild(opt0);
    }
  }

  setMode("pipeline");
}

function apiDetachPipeline() {
  MODE = "session";
  PIPE_ID = null;
  PIPE_REVIEW = null;
  LAST_RESULT = null;
  POS_POINTS = [];
  NEG_POINTS = [];
  setPtInfo();
  clearPaint();

  if (runIdSpan) runIdSpan.textContent = "-";
  if (baseImg) baseImg.src = "";
  if (maskImg) maskImg.src = "";
  if (candSel) candSel.innerHTML = "";

  setMode("session");
}

async function apiClickPipeline(u, v) {
  if (!PIPE_ID) return alert("Attach pipeline first.");

  const ckpt = samCkpt ? samCkpt.value.trim() : "";

  const fd = new FormData();
  fd.append("pipe_id", PIPE_ID);
  fd.append("u", String(u));
  fd.append("v", String(v));
  fd.append("pos", JSON.stringify(POS_POINTS));
  fd.append("neg", JSON.stringify(NEG_POINTS));
  fd.append("topk", "5");
  fd.append("candidates", "3");
  fd.append("close_k", String(parseInt(closeK.value || "3", 10)));
  fd.append("close_iters", String(parseInt(closeIters.value || "1", 10)));
  fd.append("model_type", modelType.value);
  fd.append("sam_checkpoint", ckpt);
  fd.append("device", "auto");

  const resp = await fetch("/pipeline_click", { method: "POST", body: fd });
  if (!resp.ok) return alert("Pipeline click failed: " + await resp.text());

  const result = await resp.json();
  LAST_RESULT = result;
  buildCandidatesDropdownFromResult(result);
}

async function apiClick(u, v) {
  if (MODE !== "pipeline") {
    return alert("Attach pipeline first.");
  }
  return apiClickPipeline(u, v);
}

async function apiSavePipeline() {
  if (!PIPE_ID || !candSel) return alert("Attach pipeline first.");

  const chosen = parseInt(candSel.value || "0", 10);
  const resp = await fetch("/pipeline_select", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({
      pipe_id: PIPE_ID,
      candidate_index: chosen,
      label: DEFAULT_LABEL,
      category: DEFAULT_CATEGORY
    })
  });

  if (!resp.ok) return alert("Pipeline save failed: " + await resp.text());

  const sel = await resp.json();
  alert("Saved to pipeline!\n" + (sel.selected_mask_url || ""));
}

async function apiDonePipeline() {
  if (!PIPE_ID) return alert("Attach pipeline first.");

  const resp = await fetch("/pipeline_select", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({
      pipe_id: PIPE_ID,
      candidate_index: -2,
      label: DEFAULT_LABEL,
      category: DEFAULT_CATEGORY
    })
  });

  if (!resp.ok) return alert("Done failed: " + await resp.text());

  const sel = await resp.json();
  alert("Marked done.\n" + (sel.done_url || ""));
}

let isPainting = false;
let lastPt = null;

function syncCanvasToImage() {
  if (!paintCanvas || !baseImg) return;
  const w = baseImg.naturalWidth || 0;
  const h = baseImg.naturalHeight || 0;
  if (w === 0 || h === 0) return;

  paintCanvas.width = w;
  paintCanvas.height = h;
  paintCanvas.style.width = baseImg.clientWidth + "px";
  paintCanvas.style.height = baseImg.clientHeight + "px";
}

function setPaintEnabled(on) {
  if (!paintCanvas) return;
  paintCanvas.style.display = on ? "block" : "none";
  paintCanvas.style.pointerEvents = on ? "auto" : "none";
}

function clearPaint() {
  if (!paintCanvas) return;
  const ctx = paintCanvas.getContext("2d");
  ctx.clearRect(0, 0, paintCanvas.width, paintCanvas.height);
}

function getCanvasUV(ev) {
  const rect = paintCanvas.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;
  const u = Math.round(x * (paintCanvas.width / rect.width));
  const v = Math.round(y * (paintCanvas.height / rect.height));
  return { u, v };
}

function drawLine(u0, v0, u1, v1) {
  const ctx = paintCanvas.getContext("2d");
  const mode = editMode ? editMode.value : "add";
  const r = parseInt(brushSize ? brushSize.value : "20", 10);

  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = r;

  // Draw solid onto the canvas itself
  ctx.globalAlpha = 1.0;
  ctx.strokeStyle = (mode === "erase") ? "rgb(255,0,0)" : "rgb(0,255,0)";

  ctx.beginPath();
  ctx.moveTo(u0, v0);
  ctx.lineTo(u1, v1);
  ctx.stroke();
}
async function applyEditsToCurrentMask() {
  if (!maskImg.src) return alert("No mask to edit yet.");

  const maskBitmap = await createImageBitmap(maskImg);

  const off = document.createElement("canvas");
  off.width = maskBitmap.width;
  off.height = maskBitmap.height;
  const octx = off.getContext("2d");
  octx.drawImage(maskBitmap, 0, 0);

  const maskData = octx.getImageData(0, 0, off.width, off.height);
  const m = maskData.data;

  const pOff = document.createElement("canvas");
  pOff.width = off.width;
  pOff.height = off.height;
  const pctx = pOff.getContext("2d");
  pctx.drawImage(paintCanvas, 0, 0, pOff.width, pOff.height);
  const p = pctx.getImageData(0, 0, pOff.width, pOff.height).data;

  for (let i = 0; i < m.length; i += 4) {
    const pr = p[i], pg = p[i + 1], pb = p[i + 2], pa = p[i + 3];
    if (pa === 0) continue;

    if (pg > 200 && pr < 80 && pb < 80) {
      m[i] = 255; m[i + 1] = 255; m[i + 2] = 255; m[i + 3] = 255;
    }
    if (pr > 200 && pg < 80 && pb < 80) {
      m[i] = 0; m[i + 1] = 0; m[i + 2] = 0; m[i + 3] = 255;
    }
  }

  octx.putImageData(maskData, 0, 0);
  maskImg.src = off.toDataURL("image/png");
  clearPaint();
  alert("Edits applied to mask preview.");
}

async function commitEditedMask() {
  if (!maskImg.src.startsWith("data:image/png;base64,")) {
    return alert("Mask is not edited yet. Use Apply edits first.");
  }

  const resp = await fetch("/save_edited_mask", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({
      mode: MODE === "pipeline" ? "pipeline" : "session",
      run_id: RUN_ID,
      pipe_id: PIPE_ID,
      data_url: maskImg.src
    })
  });

  if (!resp.ok) return alert("Commit failed: " + await resp.text());

  alert("Committed edited mask.");
}

if (attachBtn) attachBtn.onclick = apiAttachPipeline;
if (detachBtn) detachBtn.onclick = apiDetachPipeline;
if (clearNegBtn) clearNegBtn.onclick = () => { NEG_POINTS = []; setPtInfo(); };
if (clearPosBtn) clearPosBtn.onclick = () => { POS_POINTS = []; setPtInfo(); };
if (saveBtn) saveBtn.onclick = apiSavePipeline;
if (doneBtn) doneBtn.onclick = apiDonePipeline;
if (clearEditsBtn) clearEditsBtn.onclick = clearPaint;
if (applyEditsBtn) applyEditsBtn.onclick = applyEditsToCurrentMask;
if (commitMaskBtn) commitMaskBtn.onclick = commitEditedMask;

if (brushSize && brushVal) {
  brushVal.textContent = brushSize.value;
  brushSize.oninput = () => { brushVal.textContent = brushSize.value; };
}

if (editToggle) {
  editToggle.onchange = () => {
    setPaintEnabled(editToggle.checked);
    syncCanvasToImage();
  };
}

if (candSel) {
  candSel.onchange = () => {
    const i = parseInt(candSel.value, 10);
    setCandidate(i);
  };
}

if (baseImg) {
  baseImg.addEventListener("click", (ev) => {
    if (!baseImg.complete || baseImg.naturalWidth === 0) return;
    if (editToggle && editToggle.checked) return;

    const { u, v } = getClickUVOnImg(ev);

    if (ev.shiftKey) {
      NEG_POINTS.push([u, v]);
      setPtInfo();
      return;
    }
    if (ev.ctrlKey || ev.altKey) {
      POS_POINTS.push([u, v]);
      setPtInfo();
      return;
    }

    apiClick(u, v);
  });

  baseImg.onload = () => {
    syncCanvasToImage();
    if (editToggle && editToggle.checked) setPaintEnabled(true);
  };
}

if (paintCanvas) {
  paintCanvas.addEventListener("mousedown", (ev) => {
    if (!(editToggle && editToggle.checked)) return;
    syncCanvasToImage();
    isPainting = true;
    lastPt = getCanvasUV(ev);
  });

  paintCanvas.addEventListener("mousemove", (ev) => {
    if (!isPainting || !lastPt) return;
    const p = getCanvasUV(ev);
    drawLine(lastPt.u, lastPt.v, p.u, p.v);
    lastPt = p;
  });

  window.addEventListener("mouseup", () => {
    isPainting = false;
    lastPt = null;
  });
}

window.addEventListener("resize", () => syncCanvasToImage());

async function maybeAutoAttachFromURL() {
  const q = getQueryParams();
  if (!q.run_root) return;
  if (pipeRoot) pipeRoot.value = q.run_root;
  if (q.step && pipeStep) pipeStep.value = q.step;
  await apiAttachPipeline();
}

setMode("session");
maybeAutoAttachFromURL();