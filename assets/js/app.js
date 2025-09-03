// Detección facial: cejas, ojos (movimiento), boca – OpenCV.js + MediaPipe FaceMesh
// - Boca robusta con MAR (alto/ancho), suavizado EMA e histéresis
// - Ojos: movimiento izquierda/derecha mediante iris
// - Contadores por gesto (flanco ascendente + cooldown)
// - Envío en “tiempo real” a MockAPI (POST al iniciar, PATCH con throttle)
// - En la DB: parpadeo = OJOS MOVIÉNDOSE (izq/der), cejas = cejas elevadas, boca = boca abierta

const ui = {
  video: document.getElementById('video'),
  overlay: document.getElementById('overlay'),
  status: document.getElementById('statusBadge'),

  eyebrowState: document.getElementById('eyebrowState'),
  eyesState:    document.getElementById('eyesState'),
  mouthState:   document.getElementById('mouthState'),

  eyebrowCount: document.getElementById('eyebrowCount'),
  eyesCount:    document.getElementById('eyesCount'),
  mouthCount:   document.getElementById('mouthCount'),

  calibrationInfo: document.getElementById('calibrationInfo'),
  btnStart: document.getElementById('btnStart'),
  btnStop:  document.getElementById('btnStop'),
};

/* ======================= MockAPI (URL correcta aab4) ======================= */
const API_URL = "https://68b89969b71540504328aab4.mockapi.io/api/v1/gestos";

let dbId = null;
let lastUpdateTs = 0;
let pendingUpdate = false;
const MIN_UPDATE_MS = 500; // throttle para “tiempo real”
const ENABLE_API_LOGS = true;

function log(...args){ if (ENABLE_API_LOGS) console.log('[MockAPI]', ...args); }
function logErr(...args){ console.error('[MockAPI]', ...args); }

async function safeParse(res){
  const ct = res.headers.get('content-type') || '';
  const txt = await res.text();            // leemos el cuerpo una sola vez
  if (!txt) return null;                   // 204 o vacío
  if (ct.includes('application/json')) {
    try { return JSON.parse(txt); } catch(e) {
      logErr('JSON parse error:', e, 'body:', txt);
      return txt;
    }
  }
  return txt; // puede ser HTML/texto
}

async function dbCreateSession(){
  try{
    const payload = {
      parpadeo: 0,  // parpadeo = ojos moviéndose
      cejas: 0,
      boca: 0,
      fecha_hora: new Date().toISOString() // opcional
    };

    const res = await fetch(API_URL, {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });

    const data = await safeParse(res);
    if (!res.ok) {
      logErr('POST failed', res.status, data);
      return;
    }
    if (!data || !data.id) {
      logErr('POST ok pero sin id en la respuesta:', data);
      return;
    }
    dbId = data.id;
    log('POST ok → id:', dbId);
  }catch(e){
    logErr('POST error:', e);
  }
}

async function dbUpdate(){
  if(!dbId) { console.log('[MockAPI] Skip update: no dbId'); return; }
  try{
    const body = {
      parpadeo: counts.eyes,     // parpadeo = ojos moviéndose
      cejas:    counts.eyebrow,
      boca:     counts.mouth,
      fecha_hora: new Date().toISOString()
    };

    const res = await fetch(`${API_URL}/${dbId}`, {
      method: 'PUT',                    // ⬅️  CAMBIA AQUÍ
      mode: 'cors',                     // opcional (por claridad)
      headers: { 'Content-Type':'application/json' },
      body: JSON.stringify(body)
    });

    const txt  = await res.text();
    const data = txt ? JSON.parse(txt) : null;
    if (!res.ok) {
      console.error('[MockAPI] PUT failed', res.status, data || txt);
      if (res.status === 404) {         // si borraste el registro en el panel
        dbId = null;
        await dbCreateSession();        // vuelve a crearlo
      }
      return;
    }
    console.log('[MockAPI] PUT ok', data);
  }catch(e){
    console.error('[MockAPI] PUT error:', e);
  }
}

function scheduleDbUpdate(){
  const now = Date.now();
  const delta = now - lastUpdateTs;
  if(delta >= MIN_UPDATE_MS){
    lastUpdateTs = now;
    dbUpdate();
  }else{
    if (pendingUpdate) return;
    pendingUpdate = true;
    setTimeout(()=>{
      pendingUpdate = false;
      lastUpdateTs = Date.now();
      dbUpdate();
    }, MIN_UPDATE_MS - delta);
  }
}

// (Opcional) atrapa errores globales para verlos en consola
window.addEventListener('unhandledrejection', e => {
  logErr('Unhandled promise rejection:', e.reason || e);
});
window.addEventListener('error', e => {
  logErr('Window error:', e.message || e);
});

/* ============================== App / Detección ============================= */
let camera = null;
let running = false;
let calibrated = false;
let calibFrames = 0;
const CALIB_REQUIRED = 60; // ~2s a 30fps

// Baselines/umbrales dinámicos (se calibran al inicio)
const baseline = {
  browEye:   null, // distancia ceja–párpado
  mouthOpen: null, // alto de boca (legacy)
  mouthMAR:  null, // MAR basal (alto/ancho de boca)
  irisRatioL: 0.5,
  irisRatioR: 0.5,
};

// Umbrales
const thresholds = {
  // Cejas
  browRaiseFactor: 1.15,

  // Ojos (movimiento horizontal)
  eyeMoveDelta: 0.15,

  // Boca (MAR) — histéresis (absolutos + relativos)
  mouthOpenMAR:  0.34,  // abrir
  mouthCloseMAR: 0.27,  // cerrar
  mouthOpenMARFactor:  1.60,
  mouthCloseMARFactor: 1.30,
};

let marEMA = null;      // suavizado para MAR
const MAR_ALPHA = 0.4;

// Índices FaceMesh
const IDX = {
  // Ojos
  L_OUT: 33, L_IN: 133, R_OUT: 362, R_IN: 263,
  L_UP: 159, R_UP: 386,

  // Cejas
  BROW_L: 70, BROW_R: 300,

  // Labios
  LIP_TOP: 13, LIP_BOTTOM: 14, LIP_L: 61, LIP_R: 291,

  // Iris
  L_IRIS: [468,469,470,471,472], R_IRIS: [473,474,475,476,477]
};

// Utilidades
function lerp(a, b, t){ return a + (b - a) * t; }
function dist(a,b){ const dx=a.x-b.x, dy=a.y-b.y; return Math.hypot(dx,dy); }
function avgPoint(points){
  const s = points.reduce((acc,p)=>({x:acc.x+p.x, y:acc.y+p.y}), {x:0,y:0});
  return { x: s.x/points.length, y: s.y/points.length };
}
function setStatus(text){ ui.status.textContent = text; }
function setBadge(el, text, active){
  el.textContent = text;
  el.classList.toggle('bg-live', !!active);
  el.classList.toggle('bg-idle', !active);
}
function incCount(labelEl, value){ if(labelEl) labelEl.textContent = String(value); }

// Contadores + estados + cooldown
const counts = { eyebrow: 0, eyes: 0, mouth: 0 };
const state  = { eyebrow: false, eyes: false, mouth: false };
const lastTs = { eyebrow: 0, eyes: 0, mouth: 0 };
const COOLDOWN_MS = 300;

function onIncrement(){ scheduleDbUpdate(); }

function maybeCount(key, isActive){
  const now = performance.now();
  if (isActive && !state[key] && (now - lastTs[key] > COOLDOWN_MS)) {
    counts[key] += 1;
    lastTs[key] = now;

    if (key === 'eyebrow') incCount(ui.eyebrowCount, counts[key]);
    if (key === 'eyes')    incCount(ui.eyesCount,    counts[key]);
    if (key === 'mouth')   incCount(ui.mouthCount,   counts[key]);

    onIncrement(); // envía a MockAPI (throttleado)
  }
  state[key] = isActive;
}

// Dibujo del mallado (estilo referencia)
function drawMesh(ctx, landmarks, width, height){
  ctx.save();
  ctx.clearRect(0,0,width,height);
  ctx.drawImage(ui.video, 0, 0, width, height);

  if (typeof drawConnectors === 'function' && typeof FACEMESH_TESSELATION !== 'undefined') {
    drawConnectors(ctx, landmarks, FACEMESH_TESSELATION, { color: '#ffd800', lineWidth: 1 });
  }

  ctx.fillStyle = '#ffd800';
  for(const p of landmarks){
    const x = p.x * width, y = p.y * height;
    ctx.beginPath(); ctx.arc(x, y, 1.8, 0, Math.PI*2); ctx.fill();
  }

  ctx.restore();
}

function computeDetections(landmarks){
  const L = landmarks;

  // ---- Métricas ----
  // Cejas
  const dL = dist(L[IDX.BROW_L], L[IDX.L_UP]);
  const dR = dist(L[IDX.BROW_R], L[IDX.R_UP]);
  const browEye = (dL + dR) / 2;

  // Boca (MAR)
  const mouthV = dist(L[IDX.LIP_TOP], L[IDX.LIP_BOTTOM]);  // alto
  const mouthW = dist(L[IDX.LIP_L],   L[IDX.LIP_R]);       // ancho
  const marRaw = mouthW > 1e-6 ? (mouthV / mouthW) : 0;

  // Ojos: movimiento horizontal con iris
  const irisL = avgPoint(IDX.L_IRIS.map(i=>L[i]));
  const irisR = avgPoint(IDX.R_IRIS.map(i=>L[i]));
  const ratioL = (irisL.x - L[IDX.L_OUT].x) / (L[IDX.L_IN].x - L[IDX.L_OUT].x);
  const ratioR = (irisR.x - L[IDX.R_OUT].x) / (L[IDX.R_IN].x - L[IDX.R_OUT].x);

  if(!calibrated){
    // Calibración
    calibFrames++;
    baseline.browEye    = baseline.browEye   == null ? browEye : lerp(baseline.browEye, browEye, 1/calibFrames);
    baseline.mouthOpen  = baseline.mouthOpen == null ? mouthV  : lerp(baseline.mouthOpen, mouthV,  1/calibFrames);
    baseline.mouthMAR   = baseline.mouthMAR  == null ? marRaw  : lerp(baseline.mouthMAR,  marRaw,  1/calibFrames);
    baseline.irisRatioL = lerp(baseline.irisRatioL, ratioL, 0.2);
    baseline.irisRatioR = lerp(baseline.irisRatioR, ratioR, 0.2);

    if(calibFrames >= CALIB_REQUIRED){
      calibrated = true;
      marEMA = baseline.mouthMAR;
      ui.calibrationInfo.classList.replace('alert-secondary','alert-success');
      ui.calibrationInfo.innerHTML = '<strong>Calibración completa.</strong> ¡Puedes empezar a gesticular!';
    }
    return;
  }

  // (Opcional) filtro por pose (si se va muy de lado, evita falsos en boca)
  const eyeSpan = dist(L[IDX.L_OUT], L[IDX.R_IN] || L[IDX.L_OUT]); // R_IN existe en índices? usamos corners opuestos si no
  const poseWeird = eyeSpan < 0.12;

  // ---- Cejas ----
  const eyebrowRaised = browEye > baseline.browEye * thresholds.browRaiseFactor;
  setBadge(ui.eyebrowState, eyebrowRaised ? 'Sí' : 'No', eyebrowRaised);
  maybeCount('eyebrow', eyebrowRaised);

  // ---- Ojos (movimiento izquierda/derecha) ----
  let eyesText = 'Centro';
  if(ratioL < baseline.irisRatioL - thresholds.eyeMoveDelta &&
     ratioR < baseline.irisRatioR - thresholds.eyeMoveDelta) eyesText = 'Izquierda';
  else if(ratioL > baseline.irisRatioL + thresholds.eyeMoveDelta &&
          ratioR > baseline.irisRatioR + thresholds.eyeMoveDelta) eyesText = 'Derecha';
  setBadge(ui.eyesState, eyesText, eyesText !== 'Centro');
  maybeCount('eyes', eyesText !== 'Centro');

  // ---- Boca (MAR + EMA + histéresis) ----
  marEMA = (marEMA == null) ? marRaw : (marEMA + MAR_ALPHA * (marRaw - marEMA));
  const openThr  = Math.max(thresholds.mouthOpenMAR,  baseline.mouthMAR * thresholds.mouthOpenMARFactor);
  const closeThr = Math.max(thresholds.mouthCloseMAR, baseline.mouthMAR * thresholds.mouthCloseMARFactor);
  let mouthOpen;
  if (poseWeird) {
    mouthOpen = false;
  } else if (!state.mouth) {
    mouthOpen = marEMA > openThr;
  } else {
    mouthOpen = marEMA > closeThr;
  }
  setBadge(ui.mouthState, mouthOpen ? 'Abierta' : 'Cerrada', mouthOpen);
  maybeCount('mouth', mouthOpen);
}

async function onResults(res){
  if(!running) return;
  const w = ui.overlay.width  = ui.video.videoWidth  || 640;
  const h = ui.overlay.height = ui.video.videoHeight || 480;
  const ctx = ui.overlay.getContext('2d');

  if(res.multiFaceLandmarks && res.multiFaceLandmarks.length){
    const lm = res.multiFaceLandmarks[0];
    drawMesh(ctx, lm, w, h);
    computeDetections(lm);
    setStatus('Detectando rostro');
  } else {
    ctx.clearRect(0,0,w,h);
    setStatus('Buscando rostro…');
  }
}

function resetCountersUI(){
  incCount(ui.eyebrowCount, 0);
  incCount(ui.eyesCount, 0);
  incCount(ui.mouthCount, 0);
}

async function start(){
  if(running) return;
  running = true; calibrated = false; calibFrames = 0;

  // Reset contadores y estados por sesión
  counts.eyebrow = counts.eyes = counts.mouth = 0;
  state.eyebrow = state.eyes = state.mouth = false;
  lastTs.eyebrow = lastTs.eyes = lastTs.mouth = 0;
  marEMA = null;
  resetCountersUI();
  setStatus('Iniciando cámara…');

  await dbCreateSession(); // crea registro en MockAPI

  const faceMesh = new FaceMesh({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
  });
  faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
  });
  faceMesh.onResults(onResults);

  camera = new Camera(ui.video, {
    onFrame: async () => { await faceMesh.send({ image: ui.video }); },
    width: 640, height: 480
  });
  camera.start();

  ui.calibrationInfo.className = 'alert alert-secondary py-2 mb-0';
  ui.calibrationInfo.innerHTML = '<strong>Calibrando</strong> rostro los primeros 2 segundos… Mantén cara neutra.';
}

function stop(){
  running = false;
  if(camera){ camera.stop(); camera = null; }
  const ctx = ui.overlay.getContext('2d');
  if (ctx) ctx.clearRect(0,0,ui.overlay.width, ui.overlay.height);
  setStatus('Detenido');
}

ui.btnStart?.addEventListener('click', start);
ui.btnStop?.addEventListener('click', stop);

// Arranque manual por botón para pedir permisos de cámara.
