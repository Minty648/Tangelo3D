/* app.js 
   - Uses vendor/svd-js.min.js exposing window.SVDJS.SVD
   - Autoloads from pipeline via /api/align/attach_pipeline with ?run_root=...
   - Export saves to server using ?pipe_id=... (no run_root path issues).
   - Browser download uses robust helper (append <a> to DOM; revoke URL).
*/

/*Note:
#This script was initially generated with assistance from OpenAI Codex,
#and subsequently adapted, integrated, and tested as part of this project.
#All design decisions, modifications, and final integration into the pipeline
#were carried out by the author.
*/
console.log("ALIGN app.js LOADED", new Date().toISOString());
window.addEventListener("DOMContentLoaded", () => {
  // -------------------------
  // DOM
  // -------------------------
  const photoCanvas = document.getElementById("photoCanvas");
  const photoCtx = photoCanvas.getContext("2d");

  const threeWrap = document.getElementById("threeWrap");

  const photoStatus = document.getElementById("photoStatus");
  const depthStatus = document.getElementById("depthStatus");
  const kStatus = document.getElementById("kStatus");
  const glbStatus = document.getElementById("glbStatus");
  const pairStatus = document.getElementById("pairStatus");
  const solveStatus = document.getElementById("solveStatus");
  const pairsList = document.getElementById("pairsList");

  const btnLoadPhoto = document.getElementById("btnLoadPhoto");
  const btnLoadDepth = document.getElementById("btnLoadDepth");
  const btnLoadK = document.getElementById("btnLoadK");
  const btnLoadGLB = document.getElementById("btnLoadGLB");
  const btnResetView = document.getElementById("btnResetView");
  const btnClearPairs = document.getElementById("btnClearPairs");
  const btnDeleteLast = document.getElementById("btnDeleteLast");
  const btnSolve = document.getElementById("btnSolve");
  const btnExport = document.getElementById("btnExport");
  const btnModePair = document.getElementById("btnModePair");

  const must = [
    ["photoCanvas", photoCanvas],
    ["threeWrap", threeWrap],
    ["btnLoadPhoto", btnLoadPhoto],
    ["btnLoadDepth", btnLoadDepth],
    ["btnLoadK", btnLoadK],
    ["btnLoadGLB", btnLoadGLB],
    ["btnSolve", btnSolve],
    ["btnExport", btnExport],
    ["solveStatus", solveStatus],
  ];
  for (const [name, el] of must) {
    if (!el) {
      console.error(`Missing DOM element: ${name}`);
      return;
    }
  }

  // -------------------------
  // URL + fetch helpers
  // -------------------------
  function qp(name) {
    return new URL(window.location.href).searchParams.get(name);
  }

  async function postJSON(url, obj) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(obj),
    });
    if (!r.ok) {
      const txt = await r.text().catch(() => "");
      throw new Error(`HTTP ${r.status} on ${url}\n${txt}`);
    }
    return await r.json();
  }

  async function getJSON(url) {
    const r = await fetch(url);
    if (!r.ok) {
      const txt = await r.text().catch(() => "");
      throw new Error(`HTTP ${r.status} on ${url}\n${txt}`);
    }
    return await r.json();
  }

  async function getBuf(url) {
    const r = await fetch(url);
    if (!r.ok) {
      const txt = await r.text().catch(() => "");
      throw new Error(`HTTP ${r.status} on ${url}\n${txt}`);
    }
    return await r.arrayBuffer();
  }

  async function loadImageURL(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  }

  // -------------------------
  // Robust download helper
  // -------------------------
  function downloadJSON(filename, obj) {
    const json = JSON.stringify(obj, null, 2);
    const blob = new Blob([json], { type: "application/json" });

    // old Edge/IE fallback
    if (window.navigator && window.navigator.msSaveOrOpenBlob) {
      window.navigator.msSaveOrOpenBlob(blob, filename);
      return;
    }

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.style.display = "none";
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();

    setTimeout(() => {
      URL.revokeObjectURL(url);
      a.remove();
    }, 0);
  }

  // -------------------------
  // SVD binding (vendor svd-js.min.js)
  // -------------------------
  const SVD_FN =
    (typeof window !== "undefined" &&
      window.SVDJS &&
      typeof window.SVDJS.SVD === "function")
      ? window.SVDJS.SVD
      : null;

  if (!SVD_FN) {
    console.error("SVD backend not found. Ensure vendor/svd-js.min.js loads BEFORE app.js.");
    solveStatus.textContent = "Solve: ERROR (SVD not loaded - check script order)";
  } else {
    console.log("SVD backend OK:", SVD_FN);
  }

  function svd3x3(A) {
    if (!SVD_FN) throw new Error("SVD is not defined (svd-js not loaded).");
    const out = SVD_FN(A); // {u, q, v}
    const u = out.u;
    const v = out.v;
    const s = out.q || out.s;
    if (!u || !v || !s) {
      throw new Error("SVD returned unexpected output; expected {u, v, q}");
    }
    const sArr = Array.isArray(s) ? s : Array.from(s);
    return { u, s: sArr, v };
  }

  // -------------------------
  // Math helpers
  // -------------------------
  function mean3(pts) {
    const m = [0, 0, 0];
    for (const p of pts) {
      m[0] += p[0];
      m[1] += p[1];
      m[2] += p[2];
    }
    m[0] /= pts.length;
    m[1] /= pts.length;
    m[2] /= pts.length;
    return m;
  }

  function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul3s(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  function matMul3(A, B) {
    const C = Array.from({ length: 3 }, () => [0, 0, 0]);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        C[i][j] =
          A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
      }
    }
    return C;
  }

  function matVec3(A, v) {
    return [
      A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
      A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
      A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    ];
  }

  function matT3(A) {
    return [
      [A[0][0], A[1][0], A[2][0]],
      [A[0][1], A[1][1], A[2][1]],
      [A[0][2], A[1][2], A[2][2]],
    ];
  }

  function det3(A) {
    return (
      A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
      A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
      A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    );
  }

  // -------------------------
  // State
  // -------------------------
  let pairMode = true;

  let photoImg = null;
  let photoW = 0, photoH = 0;

  let depth = null;
  let depthW = 0, depthH = 0;

  let K = null;

  let pendingPhotoPoint = null;
  let pairs = [];
  let lastTransform = null;

  // from attach_pipeline
  let ALIGN_PIPE_ID = "";

  // -------------------------
  // Debug
  // -------------------------
  function debugPing(msg) {
    solveStatus.textContent = `DEBUG: ${msg}`;
  }

  // -------------------------
  // Utilities
  // -------------------------
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

  function setCanvasSizeToDisplay() {
    const rect = photoCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    photoCanvas.width = Math.round(rect.width * dpr);
    photoCanvas.height = Math.round(rect.height * dpr);
    photoCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function drawPhotoMarker(u, v, offX, offY, scale, color) {
    const x = offX + u * scale;
    const y = offY + v * scale;
    photoCtx.beginPath();
    photoCtx.arc(x, y, 5, 0, Math.PI * 2);
    photoCtx.fillStyle = color;
    photoCtx.fill();
    photoCtx.strokeStyle = "rgba(0,0,0,0.7)";
    photoCtx.lineWidth = 2;
    photoCtx.stroke();
  }

  function redrawPhoto() {
    if (!photoImg) {
      photoCtx.clearRect(0, 0, photoCanvas.width, photoCanvas.height);
      photoCtx.fillStyle = "#111";
      photoCtx.fillRect(0, 0, photoCanvas.width, photoCanvas.height);
      return;
    }

    const rect = photoCanvas.getBoundingClientRect();
    const cw = rect.width, ch = rect.height;

    const scale = Math.min(cw / photoW, ch / photoH);
    const drawW = photoW * scale;
    const drawH = photoH * scale;
    const offX = (cw - drawW) / 2;
    const offY = (ch - drawH) / 2;

    photoCtx.clearRect(0, 0, cw, ch);
    photoCtx.fillStyle = "#111";
    photoCtx.fillRect(0, 0, cw, ch);
    photoCtx.drawImage(photoImg, offX, offY, drawW, drawH);

    for (const p of pairs) {
      drawPhotoMarker(p.photo.u, p.photo.v, offX, offY, scale, "rgba(0,255,120,0.9)");
    }
    if (pendingPhotoPoint) {
      drawPhotoMarker(
        pendingPhotoPoint.u,
        pendingPhotoPoint.v,
        offX,
        offY,
        scale,
        "rgba(255,220,0,0.95)"
      );
    }
  }

  function getImagePixelFromCanvasEvent(ev) {
    if (!photoImg) return null;

    const rect = photoCanvas.getBoundingClientRect();
    const cx = ev.clientX - rect.left;
    const cy = ev.clientY - rect.top;

    const cw = rect.width, ch = rect.height;
    const scale = Math.min(cw / photoW, ch / photoH);
    const drawW = photoW * scale;
    const drawH = photoH * scale;
    const offX = (cw - drawW) / 2;
    const offY = (ch - drawH) / 2;

    const u = (cx - offX) / scale;
    const v = (cy - offY) / scale;

    if (u < 0 || v < 0 || u >= photoW || v >= photoH) return null;
    return { u, v };
  }

  function depthAt(u, v) {
    if (!depth) return NaN;
    const x = clamp(Math.round(u), 0, depthW - 1);
    const y = clamp(Math.round(v), 0, depthH - 1);
    return depth[y * depthW + x];
  }

  function unproject(u, v, Z) {
    const X = (u - K.cx) * Z / K.fx;
    const Y = (v - K.cy) * Z / K.fy;
    return [X, Y, Z];
  }

  function updatePairsUI() {
    pairStatus.textContent = `Pairs: ${pairs.length} (need ≥ 3, recommend 6–12)`;
    pairsList.innerHTML = "";

    pairs.forEach((p, i) => {
      const div = document.createElement("div");
      div.className = "pair";
      const left = document.createElement("div");
      left.innerHTML =
        `#${i + 1} photo(u,v)=(${p.photo.u.toFixed(1)}, ${p.photo.v.toFixed(1)}) ` +
        `depth3D=[${p.photo.X.map((x) => x.toFixed(3)).join(", ")}]` +
        `<br/>marble3D=[${p.marble.X.map((x) => x.toFixed(3)).join(", ")}]` +
        (p.err != null ? `<br/>err=${p.err.toFixed(4)} m` : "");
      const right = document.createElement("button");
      right.textContent = "Delete";
      right.onclick = () => {
        pairs.splice(i, 1);
        updatePairsUI();
        redrawPhoto();
      };
      div.appendChild(left);
      div.appendChild(right);
      pairsList.appendChild(div);
    });
  }

  // -------------------------
  // File pick helpers
  // -------------------------
  async function pickFile(accept) {
    if (window.showOpenFilePicker) {
      try {
        const [handle] = await window.showOpenFilePicker({
          multiple: false,
          types: [{ description: "Files", accept }],
        });
        return await handle.getFile();
      } catch (e) {
        if (e && e.name === "AbortError") throw e;
        console.warn("showOpenFilePicker failed, falling back to <input>:", e);
      }
    }

    const exts = [];
    for (const k of Object.keys(accept || {})) {
      for (const ext of accept[k] || []) exts.push(ext);
    }
    const acceptStr = exts.length ? exts.join(",") : "";

    return new Promise((resolve, reject) => {
      const input = document.createElement("input");
      input.type = "file";
      input.accept = acceptStr;
      input.style.display = "none";
      document.body.appendChild(input);

      input.addEventListener(
        "change",
        () => {
          const file = input.files && input.files[0] ? input.files[0] : null;
          document.body.removeChild(input);
          if (!file) return reject(new Error("No file selected"));
          resolve(file);
        },
        { once: true }
      );

      input.click();
    });
  }

  async function readJSONFile(file) {
    const txt = await file.text();
    return JSON.parse(txt);
  }
  async function readArrayBuffer(file) {
    return await file.arrayBuffer();
  }

  // -------------------------
  // Photo loading
  // -------------------------
  btnLoadPhoto.onclick = async () => {
    debugPing("Load Photo clicked");
    try {
      const file = await pickFile({ "image/*": [".png", ".jpg", ".jpeg", ".webp"] });
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        photoImg = img;
        photoW = img.naturalWidth;
        photoH = img.naturalHeight;
        photoStatus.textContent = `Photo: ${file.name} (${photoW}×${photoH})`;

        if (K && (K.width !== photoW || K.height !== photoH)) {
          kStatus.textContent = `K: loaded BUT size mismatch (K ${K.width}×${K.height} vs photo ${photoW}×${photoH})`;
        }
        redrawPhoto();
      };
      img.src = url;
    } catch (e) {
      console.warn(e);
    }
  };

  window.addEventListener("resize", () => {
    setCanvasSizeToDisplay();
    redrawPhoto();
  });

  setCanvasSizeToDisplay();
  redrawPhoto();

  // -------------------------
  // Depth loading (.f32 + .json)
  // -------------------------
  btnLoadDepth.onclick = async () => {
    debugPing("Load Depth clicked");
    try {
      const metaFile = await pickFile({ "application/json": [".json"] });
      const meta = await readJSONFile(metaFile);

      const f32File = await pickFile({ "application/octet-stream": [".f32"] });
      const buf = await readArrayBuffer(f32File);

      depthW = meta.width;
      depthH = meta.height;

      const expectedBytes = depthW * depthH * 4;
      if (buf.byteLength !== expectedBytes) {
        throw new Error(`depth.f32 byteLength mismatch. Expected ${expectedBytes}, got ${buf.byteLength}`);
      }

      depth = new Float32Array(buf);

      depthStatus.textContent = `Depth: ${f32File.name} (${depthW}×${depthH}) units=${meta.units || "?"}`;

      if (photoImg && (depthW !== photoW || depthH !== photoH)) {
        depthStatus.textContent += `  ⚠ size mismatch vs photo (${photoW}×${photoH})`;
      }
    } catch (e) {
      depthStatus.textContent = `Depth: ERROR (${e.message})`;
      console.error(e);
    }
  };

  // -------------------------
  // K loading
  // -------------------------
  btnLoadK.onclick = async () => {
    debugPing("Load K clicked");
    try {
      const file = await pickFile({ "application/json": [".json"] });
      const k = await readJSONFile(file);

      for (const key of ["fx", "fy", "cx", "cy", "width", "height"]) {
        if (!(key in k)) throw new Error(`K.json missing key: ${key}`);
      }
      K = k;
      kStatus.textContent =
        `K: ${file.name} fx=${K.fx.toFixed(2)} fy=${K.fy.toFixed(2)} cx=${K.cx.toFixed(1)} cy=${K.cy.toFixed(1)} (${K.width}×${K.height})`;

      if (photoImg && (K.width !== photoW || K.height !== photoH)) {
        kStatus.textContent += `  ⚠ size mismatch vs photo (${photoW}×${photoH})`;
      }
    } catch (e) {
      kStatus.textContent = `K: ERROR (${e.message})`;
      console.error(e);
    }
  };

  // -------------------------
  // Photo click handler
  // -------------------------
  photoCanvas.addEventListener("click", (ev) => {
    if (!pairMode) return;
    if (!photoImg || !depth || !K) {
      solveStatus.textContent = "Solve: load Photo + Depth + K first";
      return;
    }

    const pix = getImagePixelFromCanvasEvent(ev);
    if (!pix) return;

    const Z = depthAt(pix.u, pix.v);
    if (!isFinite(Z) || Z <= 0) {
      solveStatus.textContent = `Solve: clicked invalid depth at (${pix.u.toFixed(1)}, ${pix.v.toFixed(1)})`;
      return;
    }

    const X = unproject(pix.u, pix.v, Z);
    pendingPhotoPoint = { u: pix.u, v: pix.v, X };
    solveStatus.textContent = `Picked PHOTO point. Now click the matching point on Marble. Z=${Z.toFixed(3)}m`;
    redrawPhoto();
  });

  // -------------------------
  // Three.js setup
  // -------------------------
  let scene, camera, renderer, controls, raycaster;
  let glbRoot = null;

  function initThree() {
    if (!window.THREE) {
      console.error("THREE is not defined. Make sure three.min.js is included before app.js");
      solveStatus.textContent = "ERROR: THREE not loaded (check index.html script tags)";
      return;
    }
    if (!THREE.OrbitControls) {
      console.error("THREE.OrbitControls is not defined. Include OrbitControls.js");
      solveStatus.textContent = "ERROR: OrbitControls not loaded";
      return;
    }
    if (!THREE.GLTFLoader) {
      console.error("THREE.GLTFLoader is not defined. Include GLTFLoader.js");
      solveStatus.textContent = "ERROR: GLTFLoader not loaded";
      return;
    }

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x111111);

    const rect = threeWrap.getBoundingClientRect();
    camera = new THREE.PerspectiveCamera(60, rect.width / rect.height, 0.01, 5000);
    camera.position.set(0, 1.5, 3);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(rect.width, rect.height);
    threeWrap.innerHTML = "";
    threeWrap.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 1, 0);
    controls.update();

    const hemi = new THREE.HemisphereLight(0xffffff, 0x444444, 1.2);
    scene.add(hemi);
    const dir = new THREE.DirectionalLight(0xffffff, 1.0);
    dir.position.set(3, 5, 2);
    scene.add(dir);

    raycaster = new THREE.Raycaster();

    window.addEventListener("resize", () => {
      const r = threeWrap.getBoundingClientRect();
      camera.aspect = r.width / r.height;
      camera.updateProjectionMatrix();
      renderer.setSize(r.width, r.height);
    });

    renderer.domElement.addEventListener("click", onThreeClick);
    animate();
  }

  function animate() {
    requestAnimationFrame(animate);
    if (renderer && scene && camera) renderer.render(scene, camera);
  }

  function resetView() {
    camera.position.set(0, 1.5, 3);
    controls.target.set(0, 1, 0);
    controls.update();
  }

  btnResetView.onclick = () => {
    debugPing("Reset View clicked");
    resetView();
  };

  async function loadGLB(file) {
    const url = URL.createObjectURL(file);
    const loader = new THREE.GLTFLoader();
    return new Promise((resolve, reject) => {
      loader.load(url, (gltf) => resolve(gltf), undefined, (err) => reject(err));
    });
  }

  btnLoadGLB.onclick = async () => {
    debugPing("Load GLB clicked");
    try {
      const file = await pickFile({ "model/gltf-binary": [".glb"], "model/gltf+json": [".gltf"] });
      const gltf = await loadGLB(file);

      if (glbRoot) scene.remove(glbRoot);

      glbRoot = gltf.scene;
      scene.add(glbRoot);

      const box = new THREE.Box3().setFromObject(glbRoot);
      const size = new THREE.Vector3();
      box.getSize(size);
      const center = new THREE.Vector3();
      box.getCenter(center);

      controls.target.copy(center);
      camera.position.copy(center).add(
        new THREE.Vector3(
          0,
          size.y * 0.5 + 0.5,
          Math.max(size.z, size.x) * 1.2 + 1.0
        )
      );
      controls.update();

      glbStatus.textContent = `GLB: ${file.name} (bbox size: ${size.x.toFixed(2)}, ${size.y.toFixed(2)}, ${size.z.toFixed(2)})`;
    } catch (e) {
      glbStatus.textContent = `GLB: ERROR (${e.message})`;
      console.error(e);
    }
  };

  function onThreeClick(ev) {
    if (!pairMode) return;
    if (!pendingPhotoPoint) return;
    if (!glbRoot) return;

    const rect = renderer.domElement.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    const y = -(((ev.clientY - rect.top) / rect.height) * 2 - 1);

    raycaster.setFromCamera({ x, y }, camera);

    const intersects = raycaster.intersectObject(glbRoot, true);
    if (!intersects || intersects.length === 0) return;

    const hit = intersects[0];
    const pWorld = hit.point.clone();
    const marbleX = [pWorld.x, pWorld.y, pWorld.z];

    pairs.push({
      photo: pendingPhotoPoint,
      marble: { X: marbleX },
    });

    pendingPhotoPoint = null;
    solveStatus.textContent = "Added pair. Click photo again for next point.";
    updatePairsUI();
    redrawPhoto();
  }

  btnClearPairs.onclick = () => {
    debugPing("Clear Pairs clicked");
    pairs = [];
    pendingPhotoPoint = null;
    lastTransform = null;
    solveStatus.textContent = "Solve: cleared pairs";
    updatePairsUI();
    redrawPhoto();
  };

  btnDeleteLast.onclick = () => {
    debugPing("Delete Last clicked");
    if (pairs.length > 0) pairs.pop();
    pendingPhotoPoint = null;
    updatePairsUI();
    redrawPhoto();
  };

  btnModePair.onclick = () => {
    pairMode = !pairMode;
    btnModePair.textContent = `Pair Mode: ${pairMode ? "ON" : "OFF"}`;
  };

  // -------------------------
  // Umeyama Sim(3) solver
  // -------------------------
  function umeyamaSim3(srcPts, dstPts) {
    const n = srcPts.length;
    if (n < 3) throw new Error("Need at least 3 points");

    const muS = mean3(srcPts);
    const muD = mean3(dstPts);

    const X = srcPts.map((p) => sub3(p, muS));
    const Y = dstPts.map((p) => sub3(p, muD));

    const Sigma = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let i = 0; i < n; i++) {
      const y = Y[i], x = X[i];
      Sigma[0][0] += y[0] * x[0]; Sigma[0][1] += y[0] * x[1]; Sigma[0][2] += y[0] * x[2];
      Sigma[1][0] += y[1] * x[0]; Sigma[1][1] += y[1] * x[1]; Sigma[1][2] += y[1] * x[2];
      Sigma[2][0] += y[2] * x[0]; Sigma[2][1] += y[2] * x[1]; Sigma[2][2] += y[2] * x[2];
    }
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Sigma[r][c] /= n;

    let varS = 0;
    for (let i = 0; i < n; i++) varS += dot3(X[i], X[i]);
    varS /= n;

    const { u, s, v } = svd3x3(Sigma);

    let D = [[1,0,0],[0,1,0],[0,0,1]];
    const detUV = det3(u) * det3(v);
    if (detUV < 0) D[2][2] = -1;

    const Vt = matT3(v);
    const UD = matMul3(u, D);
    const R = matMul3(UD, Vt);

    const traceSD = s[0] * D[0][0] + s[1] * D[1][1] + s[2] * D[2][2];
    const scale = traceSD / varS;

    const RmuS = matVec3(R, muS);
    const t = sub3(muD, mul3s(RmuS, scale));

    return { scale, R, t };
  }

  function computeErrors(transform, srcPts, dstPts) {
    const { scale, R, t } = transform;
    let sum2 = 0;
    const errs = [];
    for (let i = 0; i < srcPts.length; i++) {
      const pred = add3(mul3s(matVec3(R, srcPts[i]), scale), t);
      const e = sub3(pred, dstPts[i]);
      const err = Math.sqrt(dot3(e, e));
      errs.push(err);
      sum2 += err * err;
    }
    const rms = Math.sqrt(sum2 / srcPts.length);
    return { rms, errs };
  }

  // -------------------------
  // Solve / Export
  // -------------------------
  btnSolve.onclick = () => {
    debugPing("Solve clicked");
    try {
      if (pairs.length < 3) {
        solveStatus.textContent = "Solve: need at least 3 pairs (recommend 6–12)";
        return;
      }

      const src = pairs.map((p) => p.marble.X);
      const dst = pairs.map((p) => p.photo.X);

      const transform = umeyamaSim3(src, dst);
      const { rms, errs } = computeErrors(transform, src, dst);

      for (let i = 0; i < pairs.length; i++) pairs[i].err = errs[i];
      updatePairsUI();

      lastTransform = {
        scale: transform.scale,
        R: transform.R,
        t: transform.t,
        rms_m: rms,
        n_pairs: pairs.length,
        notes: {
          mapping: "X_depth ≈ scale * R * X_marble + t",
          depth_frame: "OpenCV-like camera coords (+X right, +Y down, +Z forward)",
          marble_frame: "Three.js world coords for the loaded GLB",
        },
      };

      solveStatus.textContent = `Solve: OK. scale=${transform.scale.toFixed(6)} RMS=${rms.toFixed(4)} m (lower is better)`;
    } catch (e) {
      solveStatus.textContent = `Solve: ERROR (${e.message})`;
      console.error(e);
    }
  };

  btnExport.onclick = async () => {
    debugPing("Export clicked");
    try {
      if (!lastTransform) {
        solveStatus.textContent = "Export: run Solve first";
        return;
      }

      const out = {
        ...lastTransform,
        pairs: pairs.map(p => ({
          photo_uv: [p.photo.u, p.photo.v],
          photo_X: p.photo.X,
          marble_X: p.marble.X,
          err_m: p.err ?? null
        }))
      };

      // 1) Always attempt a local browser download
      downloadJSON("transform.json", out);

      // 2) Save to server using pipe_id (no run_root needed)
      if (!ALIGN_PIPE_ID) {
        solveStatus.textContent =
          "Export: downloaded transform.json \n" +
          "Server save skipped (no pipe_id). If you opened this tool manually, just move the file into:\n" +
          "YOUR_RUN_ROOT\\align\\transform.json";
        return;
      }

      // Legacy mode: body is the transform dict; server recovers run_root from pipe state
// 2) Save to server using pipe_id (no run_root needed)
const pid = ALIGN_PIPE_ID; // <— use the local variable you already set

if (!pid) {
  solveStatus.textContent =
    "Export: downloaded transform.json \n" +
    "Server save skipped (no pipe_id). If you opened this tool manually, just move the file into:\n" +
    "YOUR_RUN_ROOT\\align\\transform.json";
  return;
}

const saveUrl = "/api/align/transform"; // keep simple
await postJSON(`${saveUrl}?pipe_id=${encodeURIComponent(pid)}`, out);

      solveStatus.textContent =
        "Export: downloaded transform.json  and saved into run_root\\align\\transform.json \n" +
        "If your browser blocks downloads, use:\n" +
        `/api/align/transform_download?pipe_id=${ALIGN_PIPE_ID}`;

    } catch (e) {
      solveStatus.textContent = `Export: ERROR (${e.message})`;
      console.error(e);
    }
  };

  // -------------------------
  // Boot
  // -------------------------
  initThree();
  updatePairsUI();

  async function autoloadFromPipeline() {
    const run_root = qp("run_root");
    if (!run_root) return;

    solveStatus.textContent = "Autoload: attaching pipeline run...";

    const bundle = await postJSON("/api/align/attach_pipeline", { run_root });

    window.__ALIGN_PIPE_ID__ = bundle.pipe_id || "";
    window.__SAVE_URL__ = bundle.save_transform_url || "/api/align/transform";

    // store pipe_id for saving/export fallback
    ALIGN_PIPE_ID = bundle.pipe_id || "";

    // --- Photo ---
    photoImg = await loadImageURL(bundle.photo_url);
    photoW = photoImg.naturalWidth;
    photoH = photoImg.naturalHeight;
    photoStatus.textContent = `Photo: autoloaded (${photoW}×${photoH})`;
    redrawPhoto();

    // --- K ---
    K = await getJSON(bundle.k_url);
    kStatus.textContent = `K: autoloaded fx=${K.fx.toFixed(2)} fy=${K.fy.toFixed(2)} cx=${K.cx.toFixed(1)} cy=${K.cy.toFixed(1)} (${K.width}×${K.height})`;

    // --- Depth ---
    const meta = await getJSON(bundle.depth_meta_url);
    const buf = await getBuf(bundle.depth_f32_url);

    depthW = meta.width;
    depthH = meta.height;

    const expectedBytes = depthW * depthH * 4;
    if (buf.byteLength !== expectedBytes) {
      throw new Error(`depth.f32 mismatch expected=${expectedBytes} got=${buf.byteLength}`);
    }
    depth = new Float32Array(buf);
    depthStatus.textContent = `Depth: autoloaded (${depthW}×${depthH}) units=${meta.units || "?"}`;

    // --- GLB ---
    const loader = new THREE.GLTFLoader();
    await new Promise((resolve, reject) => {
      loader.load(
        bundle.glb_url,
        (gltf) => {
          if (glbRoot) scene.remove(glbRoot);
          glbRoot = gltf.scene;
          scene.add(glbRoot);
          glbStatus.textContent = "GLB: autoloaded";
          resolve();
        },
        undefined,
        reject
      );
    });

    solveStatus.textContent = "Autoload: OK — start picking pairs";
  }

  autoloadFromPipeline().catch((e) => {
    console.error(e);
    solveStatus.textContent = `Autoload: ERROR (${e.message})`;
  });
});