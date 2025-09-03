// Detección facial: cejas, ojos, boca – OpenCV.js + MediaPipe FaceMesh
// - Boca robusta con MAR (alto/ancho), suavizado EMA e histéresis
// - Contadores por gesto (flanco ascendente + cooldown)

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

let camera = null;
let running = false;
let calibrated = false;
let calibFrames = 0;
const CALIB_REQUIRED = 60; // ~2s a 30fps

// Baselines/umbrales dinámicos (se calibran al inicio)
const baseline = {
  browEye:   null, // distancia ceja–párpado
  mouthOpen: null, // distancia vertical labios (legacy, opcional)
  mouthMAR:  null, // MAR basal (alto/ancho de boca)
  irisRatioL: 0.5, // 0..1 posición horizontal ojo izq
  irisRatioR: 0.5, // 0..1 posición horizontal ojo der
};

// Umbrales
const thresholds = {
  // Cejas
  browRaiseFactor: 1.15, // >15% respecto a neutro

  // Ojos
  eyeMoveDelta: 0.15,    // desviación de iris desde el centro basal

  // Boca (MAR) — combinamos absolutos + relativos al MAR basal (histéresis)
  mouthOpenMAR:  0.34, // abrir (absoluto)
  mouthCloseMAR: 0.27, // cerrar (absoluto)
  mouthOpenMARFactor:  1.60, // abrir relativo a MAR basal
  mouthCloseMARFactor: 1.30, // cerrar relativo a MAR basal
};

// Suavizado temporal del MAR
let marEMA = null;        // Exponential Moving Average del MAR
const MAR_ALPHA = 0.4;    // 0.2–0.5 razonable

// Índices útiles de FaceMesh
// Ojo izq: corners 33 (externo), 133 (interno); párpado sup 159
// Ojo der: corners 362 (externo), 263 (interno); párpado sup 386
// Cejas aprox: 70 (izq), 300 (der)
// Labios: 13 (sup), 14 (inf), 61 (izq), 291 (der)
const IDX = {
  L_OUT: 33, L_IN: 133, R_OUT: 362, R_IN: 263,
  L_UP: 159, R_UP: 386,
  BROW_L: 70, BROW_R: 300,
  LIP_TOP: 13, LIP_BOTTOM: 14, LIP_L: 61, LIP_R: 291,
  // Iris (con refineLandmarks)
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
function incCount(labelEl, value){ labelEl.textContent = String(value); }

// Contadores + estados + cooldown
const counts = { eyebrow: 0, eyes: 0, mouth: 0 };
const state  = { eyebrow: false, eyes: false, mouth: false };
const lastTs = { eyebrow: 0, eyes: 0, mouth: 0 };
const COOLDOWN_MS = 500;

function maybeCount(key, isActive){
  const now = performance.now();
  if (isActive && !state[key] && (now - lastTs[key] > COOLDOWN_MS)) {
    counts[key] += 1;
    lastTs[key] = now;
    if (key === 'eyebrow') incCount(ui.eyebrowCount, counts[key]);
    if (key === 'eyes')    incCount(ui.eyesCount,    counts[key]);
    if (key === 'mouth')   incCount(ui.mouthCount,   counts[key]);
  }
  state[key] = isActive;
}

// Dibujo del mallado (estilo referencia)
function drawMesh(ctx, landmarks, width, height){
  ctx.save();
  ctx.clearRect(0,0,width,height);
  ctx.drawImage(ui.video, 0, 0, width, height);

  // Tesselado completo
  if (typeof drawConnectors === 'function' && typeof FACEMESH_TESSELATION !== 'undefined') {
    drawConnectors(ctx, landmarks, FACEMESH_TESSELATION, { color: '#ffd800', lineWidth: 1 });
  }

  // Puntos principales (más visibles)
  ctx.fillStyle = '#ffd800';
  for(const p of landmarks){
    const x = p.x * width, y = p.y * height;
    ctx.beginPath(); ctx.arc(x, y, 1.8, 0, Math.PI*2); ctx.fill();
  }

  ctx.restore();
}

function computeDetections(landmarks){
  const L = landmarks;

  // --- Métricas base ---
  // Cejas
  const dL = dist(L[IDX.BROW_L], L[IDX.L_UP]);
  const dR = dist(L[IDX.BROW_R], L[IDX.R_UP]);
  const browEye = (dL + dR) / 2;

  // Boca
  const mouthV = dist(L[IDX.LIP_TOP], L[IDX.LIP_BOTTOM]); // alto
  const mouthW = dist(L[IDX.LIP_L],   L[IDX.LIP_R]);      // ancho
  const marRaw = mouthW > 1e-6 ? (mouthV / mouthW) : 0;   // MAR

  // Ojos (iris)
  const irisL = avgPoint(IDX.L_IRIS.map(i=>L[i]));
  const irisR = avgPoint(IDX.R_IRIS.map(i=>L[i]));
  const ratioL = (irisL.x - L[IDX.L_OUT].x) / (L[IDX.L_IN].x - L[IDX.L_OUT].x);
  const ratioR = (irisR.x - L[IDX.R_OUT].x) / (L[IDX.R_IN].x - L[IDX.R_OUT].x);

  if(!calibrated){
    // Calibración (promedios incrementales)
    calibFrames++;
    baseline.browEye   = baseline.browEye   == null ? browEye : lerp(baseline.browEye, browEye, 1/calibFrames);
    baseline.mouthOpen = baseline.mouthOpen == null ? mouthV  : lerp(baseline.mouthOpen, mouthV,  1/calibFrames);
    baseline.mouthMAR  = baseline.mouthMAR  == null ? marRaw  : lerp(baseline.mouthMAR,  marRaw,  1/calibFrames);
    baseline.irisRatioL = lerp(baseline.irisRatioL, ratioL, 0.2);
    baseline.irisRatioR = lerp(baseline.irisRatioR, ratioR, 0.2);

    if(calibFrames >= CALIB_REQUIRED){
      calibrated = true;
      marEMA = baseline.mouthMAR; // arrancar EMA cerca del basal
      ui.calibrationInfo.classList.replace('alert-secondary','alert-success');
      ui.calibrationInfo.innerHTML = '<strong>Calibración completa.</strong> ¡Puedes empezar a gesticular!';
    }
    return; // no emitir detecciones hasta calibrar
  }

  // --- (Opcional) filtro por pose: si cara muy de perfil/lejos, evita boca abierta ---
  const eyeSpan = dist(L[IDX.L_OUT], L[IDX.R_IN]); // referencia de escala/pose
  const poseWeird = eyeSpan < 0.12; // ajusta 0.10–0.16 según tu cámara
  // -------------------------------------------------------------------------------

  // --- Cejas ---
  const eyebrowRaised = browEye > baseline.browEye * thresholds.browRaiseFactor;
  setBadge(ui.eyebrowState, eyebrowRaised ? 'Sí' : 'No', eyebrowRaised);
  maybeCount('eyebrow', eyebrowRaised);

  // --- Ojos (izq/der) ---
  let eyesText = 'Centro';
  if(ratioL < baseline.irisRatioL - thresholds.eyeMoveDelta &&
     ratioR < baseline.irisRatioR - thresholds.eyeMoveDelta) eyesText = 'Izquierda';
  else if(ratioL > baseline.irisRatioL + thresholds.eyeMoveDelta &&
          ratioR > baseline.irisRatioR + thresholds.eyeMoveDelta) eyesText = 'Derecha';
  setBadge(ui.eyesState, eyesText, eyesText !== 'Centro');
  maybeCount('eyes', eyesText !== 'Centro');

  // --- Boca (MAR + EMA + histéresis) ---
  // Suavizado
  marEMA = (marEMA == null) ? marRaw : (marEMA + MAR_ALPHA * (marRaw - marEMA));

  // Umbrales combinados (absolutos vs relativos al basal)
  const openThr  = Math.max(thresholds.mouthOpenMAR,  baseline.mouthMAR * thresholds.mouthOpenMARFactor);
  const closeThr = Math.max(thresholds.mouthCloseMAR, baseline.mouthMAR * thresholds.mouthCloseMARFactor);

  let mouthOpen;
  if (poseWeird) {
    // Si la pose es rara, fuerza a cerrado (evita falsos)
    mouthOpen = false;
  } else if (!state.mouth) {
    // flanco ascendente: exige umbral alto
    mouthOpen = marEMA > openThr;
  } else {
    // mantener abierto hasta bajar del umbral más bajo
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

function start(){
  if(running) return;
  running = true; calibrated = false; calibFrames = 0;

  // Reset contadores y estados por sesión
  counts.eyebrow = counts.eyes = counts.mouth = 0;
  state.eyebrow = state.eyes = state.mouth = false;
  lastTs.eyebrow = lastTs.eyes = lastTs.mouth = 0;
  marEMA = null;
  resetCountersUI();

  setStatus('Iniciando cámara…');

  const faceMesh = new FaceMesh({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`
  });
  faceMesh.setOptions({
    maxNumFaces: 1,
    refineLandmarks: true, // activa iris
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
