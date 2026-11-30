// map_renderer.js — Smooth 2x2 Terrain/Hegemony Rasterizer, Pan & Zoom, Vector Rivers, Directional Treaties & Float Reticle

const baseMapCanvas = document.createElement('canvas');
baseMapCanvas.width = 256; baseMapCanvas.height = 256;
const offHi = document.createElement('canvas');
offHi.width = 360; offHi.height = 360;
let hiValid = false;
let _elevBuf = new Float32Array(512 * 512);

let view = { scale: 1.0, panX: 0.0, panY: 0.0, dragging: false, moved: false, lastMX: 0, lastMY: 0 };
let lastRasterBounds = { x0: 0, y0: 0, vw: 600, vh: 600 };
let zoomRasterTimer = null;
let mapDim = 600;
let hoverHegId = -1;

function getPopRGB(val) {
  if (val < 0.005) return null;
  if (val < 0.15) { const t = (val - 0.005) / 0.145; return [Math.floor(70 + t * 45), Math.floor(20 + t * 25), 20]; }
  if (val < 0.60) { const t = (val - 0.15) / 0.45; return [Math.floor(115 + t * 65), Math.floor(45 + t * 55), 20]; }
  if (val < 1.80) { const t = (val - 0.60) / 1.20; return [Math.floor(180 + t * 60), Math.floor(100 + t * 90), Math.floor(20 + t * 30)]; }
  if (val < 4.50) { const t = (val - 1.80) / 2.70; return [Math.floor(240 - t * 100), Math.floor(190 + t * 50), Math.floor(50 + t * 180)]; }
  const t = Math.min(1.0, (val - 4.50) / 5.0);
  return [Math.floor(140 + t * 115), Math.floor(240 - t * 40), 255];
}

function syncMapDim() {
  const c = document.getElementById('gridCanvas');
  mapDim = Math.max(1, Math.min(c.width, c.height));
}

function clampPan() {
  const c = document.getElementById('gridCanvas');
  syncMapDim();
  const scaledDim = mapDim * view.scale;
  view.panX = scaledDim <= c.width ? (c.width - scaledDim) * 0.5 : Math.min(0, Math.max(c.width - scaledDim, view.panX));
  view.panY = scaledDim <= c.height ? (c.height - scaledDim) * 0.5 : Math.min(0, Math.max(c.height - scaledDim, view.panY));
  safeSet('zoomDisplay', `${view.scale.toFixed(1)}×`);
}

function resetZoom() {
  const c = document.getElementById('gridCanvas');
  syncMapDim();
  view.scale = 1.0;
  view.panX = (c.width - mapDim) * 0.5;
  view.panY = (c.height - mapDim) * 0.5;
  hiValid = false;
  clampPan();
  renderGrid();
}

function scheduleZoomRaster() {
  if (zoomRasterTimer) clearTimeout(zoomRasterTimer);
  zoomRasterTimer = setTimeout(() => {
    if (view.scale > 1.05) rebuildZoomMap();
    else hiValid = false;
    renderGrid();
  }, 65);
}

function fastBilerp(arr, rf, cf, N) {
  const r0 = rf <= 0 ? 0 : (rf >= N - 1 ? N - 1 : rf | 0);
  const c0 = cf <= 0 ? 0 : (cf >= N - 1 ? N - 1 : cf | 0);
  const r1 = r0 + 1 < N ? r0 + 1 : r0, c1 = c0 + 1 < N ? c0 + 1 : c0;
  const fr = rf <= 0 ? 0 : (rf >= N - 1 ? 0 : rf - r0), fc = cf <= 0 ? 0 : (cf >= N - 1 ? 0 : cf - c0);
  const dr = fr * fr * (3.0 - 2.0 * fr), dc = fc * fc * (3.0 - 2.0 * fc);
  const row0 = r0 * N, row1 = r1 * N;
  return (arr[row0 + c0] * (1 - dc) + arr[row0 + c1] * dc) * (1 - dr) + (arr[row1 + c0] * (1 - dc) + arr[row1 + c1] * dc) * dr;
}

function hash2(ix, iy) {
  let n = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263)) | 0;
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296.0;
}

function valueNoise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
  return ((hash2(ix, iy) * (1 - ux) + hash2(ix + 1, iy) * ux) * (1 - uy) + (hash2(ix, iy + 1) * (1 - ux) + hash2(ix + 1, iy + 1) * ux) * uy) * 2.0 - 1.0;
}

function microRelief(u, v, z = 1.0) {
  let val = 0.50 * valueNoise(u * 1.25, v * 1.25) + 0.30 * valueNoise(u * 3.10 + 17.3, v * 3.10 - 9.7) + 0.14 * valueNoise(u * 6.80 - 31.1, v * 6.80 + 23.4);
  if (z > 1.5) val += Math.min(1.0, (z - 1.5) / 2.5) * 0.08 * valueNoise(u * 14.5 + 41.7, v * 14.5 - 19.2);
  if (z > 3.0) val += Math.min(1.0, (z - 3.0) / 3.0) * 0.045 * valueNoise(u * 30.0 - 11.4, v * 30.0 + 53.8);
  return val;
}

function rasterizeRegion(targetCanvas, Mw, Mh, uMin, uMax, vMin, vMax, zoomScale = 1.0) {
  if (!gridData || !gridData.planes) return;
  if (targetCanvas.width !== Mw || targetCanvas.height !== Mh) { targetCanvas.width = Mw; targetCanvas.height = Mh; }
  if (_elevBuf.length < Mw * Mh) _elevBuf = new Float32Array(Mw * Mh);

  const N = gridData.size, NN = N * N, planes = gridData.planes;
  const pElev = planes.subarray(0, NN), pPop = planes.subarray(NN, 2 * NN);
  const pHead = planes.subarray(12 * NN, 13 * NN), pSynth = planes.subarray(13 * NN, 14 * NN), pHeg = planes.subarray(14 * NN, 15 * NN);
  const overlay = document.getElementById('overlaySelect').value;
  const opacity = parseInt(document.getElementById('opacitySlider').value) / 100.0;
  const pOvr = planes.subarray((PLANE[overlay] ?? 0) * NN, ((PLANE[overlay] ?? 0) + 1) * NN);

  const polities = gridData.polities || [], colorMap = gridData.polity_colors || {};
  const maxPid = polities.reduce((m, p) => Math.max(m, p.id), 16) + 2;
  const polR = new Float32Array(maxPid), polG = new Float32Array(maxPid), polB = new Float32Array(maxPid), polInst = new Float32Array(maxPid);
  for (const p of polities) {
    const rgb = colorMap[p.id] || [160, 160, 160];
    const inst = p.institutionalization ?? (p.is_standardized ? 0.90 : 0.30);
    const gray = 0.30 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2];
    const satK = 0.45 + 0.55 * inst, lumK = 0.65 + 0.35 * inst;
    polR[p.id] = (gray + (rgb[0] - gray) * satK) * lumK;
    polG[p.id] = (gray + (rgb[1] - gray) * satK) * lumK;
    polB[p.id] = (gray + (rgb[2] - gray) * satK) * lumK;
    polInst[p.id] = inst;
  }

  const octx = targetCanvas.getContext('2d'), img = octx.createImageData(Mw, Mh), px = img.data;
  const stepU = (uMax - uMin) / Mw, stepV = (vMax - vMin) / Mh;

  for (let rm = 0; rm < Mh; rm++) {
    const vPos = vMin + (rm + 0.5) * stepV, rf = vPos - 0.5, rowOff = rm * Mw;
    for (let cm = 0; cm < Mw; cm++) {
      const uPos = uMin + (cm + 0.5) * stepU, cf = uPos - 0.5;
      const nNoise = microRelief(uPos, vPos, zoomScale);
      const wx = microRelief(uPos * 1.15 + 5.2, vPos * 1.15 - 3.1, 1.0);
      const wy = microRelief(uPos * 1.15 - 7.9, vPos * 1.15 + 4.4, 1.0);
      const elevRaw = fastBilerp(pElev, rf + 0.42 * wy, cf + 0.42 * wx, N);
      _elevBuf[rowOff + cm] = elevRaw > 0.0 ? Math.max(0.004, elevRaw + 0.032 * nNoise) : Math.min(-0.002, elevRaw + 0.015 * nNoise);
    }
  }

  const shadeGain = 14.0 + 3.0 * Math.min(4.0, zoomScale);
  for (let rm = 0; rm < Mh; rm++) {
    const vPos = vMin + (rm + 0.5) * stepV, rf = vPos - 0.5, rowOff = rm * Mw;
    for (let cm = 0; cm < Mw; cm++) {
      const idxM = rowOff + cm, elev = _elevBuf[idxM];
      let tR, tG, tB;
      if (elev <= 0.0) {
        const shallow = Math.max(0.0, 1.0 - Math.min(1.0, -elev));
        tR = (8 + shallow * 18) | 0; tG = (22 + shallow * 68) | 0; tB = (68 + shallow * 108) | 0;
      } else {
        const eR = cm + 1 < Mw ? _elevBuf[idxM + 1] : elev, eL = cm > 0 ? _elevBuf[idxM - 1] : elev;
        const lum = Math.max(28, Math.min(232, (elev * 165 + 36 + shadeGain * (eR - eL)) | 0));
        tR = lum; tG = Math.min(245, lum + 15); tB = Math.max(10, lum - 10);
      }

      if (overlay !== "none" && opacity > 0.0) {
        const uPos = uMin + (cm + 0.5) * stepU, cf = uPos - 0.5;
        const wx = microRelief(uPos * 1.15 + 5.2, vPos * 1.15 - 3.1, 1.0);
        const wy = microRelief(uPos * 1.15 - 7.9, vPos * 1.15 + 4.4, 1.0);
        let oR = 0, oG = 0, oB = 0, oA = 0.0;

        if (overlay === "hegemony") {
          if (elev > 0.0) {
            const hRf = rf + 0.45 * wy, hCf = cf + 0.45 * wx;
            const hr0 = hRf <= 0 ? 0 : (hRf >= N - 1 ? N - 1 : hRf | 0), hc0 = hCf <= 0 ? 0 : (hCf >= N - 1 ? N - 1 : hCf | 0);
            const hr1 = hr0 + 1 < N ? hr0 + 1 : hr0, hc1 = hc0 + 1 < N ? hc0 + 1 : hc0;
            const p00 = Math.round(pHeg[hr0 * N + hc0]), p01 = Math.round(pHeg[hr0 * N + hc1]);
            const p10 = Math.round(pHeg[hr1 * N + hc0]), p11 = Math.round(pHeg[hr1 * N + hc1]);

            let pid = p00, bestW = 1.0;
            if (p00 !== p01 || p00 !== p10 || p00 !== p11) {
              const fhr = hRf <= 0 ? 0 : (hRf >= N - 1 ? 0 : hRf - hr0), fhc = hCf <= 0 ? 0 : (hCf >= N - 1 ? 0 : hCf - hc0);
              const dr = fhr * fhr * (3.0 - 2.0 * fhr), dc = fhc * fhc * (3.0 - 2.0 * fhc);
              const cands = [p00, p01, p10, p11], ws = [(1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc];
              pid = -1; bestW = 0.0;
              for (let i = 0; i < 4; i++) {
                const idC = cands[i]; if (idC < 0) continue;
                let tot = 0.0; for (let j = 0; j < 4; j++) if (cands[j] === idC) tot += ws[j];
                if (tot > bestW) { bestW = tot; pid = idC; }
              }
              if (bestW < 0.42) pid = -1;
            }
            const pop = fastBilerp(pPop, rf + 0.42 * wy, cf + 0.42 * wx, N);
            if (pid >= 0 && pid < maxPid && pop >= 0.002) {
              const inst = polInst[pid], hTint = (fastBilerp(pHead, rf, cf, N) - 0.5) * 42.0, sTint = (fastBilerp(pSynth, rf, cf, N) - 0.5) * 32.0;
              const edgeLine = bestW < 0.62 ? 0.72 : 1.0;
              oR = Math.max(0, Math.min(255, (polR[pid] + hTint) * edgeLine));
              oG = Math.max(0, Math.min(255, (polG[pid] + sTint) * edgeLine));
              oB = Math.max(0, Math.min(255, (polB[pid] - hTint * 0.5) * edgeLine));
              oA = opacity * Math.min(0.92, Math.max(0.24, (0.22 + 0.70 * inst) * (0.35 + 0.65 * (pop > 0.35 ? 1.0 : pop / 0.35))));
            }
          }
        } else {
          const val = fastBilerp(pOvr, rf + 0.42 * wy, cf + 0.42 * wx, N);
          oA = opacity;
          if (overlay === 'population') { const rgb = getPopRGB(val); if (rgb) [oR, oG, oB] = rgb; else oA = 0.0; }
          else if (overlay === 'scarcity') {
            if (elev > 0.0 && val >= 0.02) { const f = Math.min(1.0, val / 1.0); oR = 160 + f * 95; oG = 140 - f * 115; oB = 30; } else oA = 0.0;
          }
          else if (overlay === 'temperature') {
            if (val < 0.25) { const f = val / 0.25; oR = 20 + f * 40; oG = 60 + f * 120; oB = 190 + f * 65; }
            else if (val < 0.55) { const f = (val - 0.25) / 0.30; oR = 60 + f * 70; oG = 180 + f * 50; oB = 255 - f * 180; }
            else if (val < 0.80) { const f = (val - 0.55) / 0.25; oR = 130 + f * 125; oG = 230 - f * 80; oB = 75 - f * 55; }
            else { const f = Math.min(1.0, (val - 0.80) / 0.20); oR = 255; oG = 150 - f * 120; oB = 20; }
          }
          else if (overlay === 'fauna') { if (val >= 0.05) { const f = Math.min(1.0, val / 2.5); oR = 60 + f * 180; oG = 120 + f * 100; oB = 30 + f * 20; } else oA = 0.0; }
          else if (overlay === 'prestige') { if (val >= 0.05) { oR = val * 240 + 20; oG = val * 180 + 20; oB = 40; } else oA = 0.0; }
          else if (overlay === 'permeability') { oR = (1 - val) * 240; oG = val * 210; oB = val * 240; }
          else if (overlay === 'complexity') { oR = val * 240; oG = 40; oB = (1 - val) * 240; }
          else if (overlay === 'head_directionality') { oR = val * 240 + 30; oG = val * 180; oB = (1 - val) * 240; }
          else if (overlay === 'synthesis_index') { oR = (1 - val) * 200 + 30; oG = val * 220; oB = 180; }
          else if (overlay === 'humidity') { oR = 15; oG = val * 160 + 30; oB = val * 220 + 30; }
          else if (overlay === 'vegetation') { oR = 20; oG = val * 210 + 35; oB = 45; }
        }
        if (oA > 0.0) { tR = tR * (1 - oA) + oR * oA; tG = tG * (1 - oA) + oG * oA; tB = tB * (1 - oA) + oB * oA; }
      }
      const idx = idxM * 4;
      px[idx] = tR; px[idx + 1] = tG; px[idx + 2] = tB; px[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
}

function rebuildStaticMap() {
  if (!gridData) return;
  rasterizeRegion(baseMapCanvas, 256, 256, 0, gridData.size, 0, gridData.size, 1.0);
  if (view.scale > 1.05) rebuildZoomMap(); else hiValid = false;
  staticDirty = false;
}

function rebuildZoomMap() {
  if (!gridData) return;
  const cEl = document.getElementById('gridCanvas'), W = cEl.width, H = cEl.height, N = gridData.size;
  syncMapDim();
  const rawX0 = -view.panX / view.scale, rawY0 = -view.panY / view.scale, rawVW = W / view.scale, rawVH = H / view.scale;
  const x0 = Math.max(0, rawX0 - rawVW * 0.14), y0 = Math.max(0, rawY0 - rawVH * 0.14);
  const x1 = Math.min(mapDim, rawX0 + rawVW * 1.14), y1 = Math.min(mapDim, rawY0 + rawVH * 1.14);
  if (x1 <= x0 || y1 <= y0) { hiValid = false; return; }
  const vw = x1 - x0, vh = y1 - y0;
  const Mw = Math.min(480, Math.max(260, Math.round(vw * view.scale))), Mh = Math.min(480, Math.max(260, Math.round(vh * view.scale)));
  lastRasterBounds = { x0, y0, vw, vh };
  rasterizeRegion(offHi, Mw, Mh, x0 * (N / mapDim), x1 * (N / mapDim), y0 * (N / mapDim), y1 * (N / mapDim), view.scale);
  hiValid = true;
}

function drawArrowhead(ctx, fromX, fromY, toX, toY, size, color) {
  const ang = Math.atan2(toY - fromY, toX - fromX);
  ctx.save();
  ctx.translate(toX, toY);
  ctx.rotate(ang);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(-size * 1.5, -size * 0.75);
  ctx.lineTo(-size * 1.5, size * 0.75);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawTreatyLines(ctx, cellW, cellH, invS) {
  const modeEl = document.getElementById('treatyModeSelect');
  const treatyMode = modeEl ? modeEl.value : 'selected';
  if (treatyMode === 'off' || !gridData.contracts || !gridData.polities || !gridData.planes) return;

  const selHegId = Math.round(pVal('hegemony', selectedY, selectedX));
  if (treatyMode === 'selected' && selHegId < 0 && hoverHegId < 0) return;

  const pById = new Map(gridData.polities.map(p => [p.id, p]));
  const styles = {
    "War":                 { col: "#f85149", dash: [5 * invS, 3 * invS], icon: "⚔", label: "WAR" },
    "Tributary Vassalage": { col: "#ffd700", dash: [],                   icon: "→", label: "TRIBUTE" },
    "Defensive Alliance":  { col: "#7ee787", dash: [7 * invS, 3 * invS], icon: "⛨", label: "ALLY" },
    "Trade Pact":          { col: "#58a6ff", dash: [3 * invS, 3 * invS], icon: "⇄", label: "TRADE" },
    "Border Truce":        { col: "#c9d1d9", dash: [2 * invS, 4 * invS], icon: "🏳", label: "TRUCE" },
  };

  for (const ct of gridData.contracts) {
    const isSel = (selHegId >= 0) && (ct.party_a === selHegId || ct.party_b === selHegId);
    const isHov = (hoverHegId >= 0) && (ct.party_a === hoverHegId || ct.party_b === hoverHegId);
    if (treatyMode === 'selected' && !isSel && !isHov) continue;

    const pa = pById.get(ct.party_a), pb = pById.get(ct.party_b);
    if (!pa || !pb) continue;

    const ax = (pa.x + 0.5) * cellW, ay = (pa.y + 0.5) * cellH;
    const bx = (pb.x + 0.5) * cellW, by = (pb.y + 0.5) * cellH;
    const st = styles[ct.kind] || { col: "#c9d1d9", dash: [4 * invS, 3 * invS], icon: "•", label: ct.kind };
    const lineAlpha = (treatyMode === 'selected' && !isSel) ? 0.55 : 0.92;

    ctx.save();
    ctx.globalAlpha = lineAlpha;
    ctx.lineCap = "round";

    // Dark halo under-stroke so lines remain legible over bright terrain/polities
    ctx.setLineDash(st.dash);
    ctx.strokeStyle = "rgba(10, 13, 18, 0.78)";
    ctx.lineWidth = 3.4 * invS;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();

    ctx.strokeStyle = st.col;
    ctx.lineWidth = 1.8 * invS;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.setLineDash([]);

    const mx = 0.5 * (ax + bx), my = 0.5 * (ay + by);
    if (ct.kind === "Tributary Vassalage") {
      // Arrow points from Vassal (pb) -> Suzerain (pa) to indicate tribute & fealty direction
      drawArrowhead(ctx, bx, by, mx + 0.14 * (ax - bx), my + 0.14 * (ay - by), 4.8 * invS, st.col);
    } else if (ct.kind === "War") {
      // Arrow points from Aggressor (pa) -> Defender (pb)
      drawArrowhead(ctx, ax, ay, mx + 0.16 * (bx - ax), my + 0.16 * (by - ay), 4.5 * invS, st.col);
    }

    if (isSel || isHov || view.scale >= 1.3) {
      const remTxt = (ct.remaining !== undefined && (isSel || isHov)) ? ` ${ct.remaining}e` : '';
      const badgeText = `${st.icon} ${st.label}${remTxt}`;
      ctx.font = `700 ${Math.max(2.5, 8.5 * invS)}px Segoe UI, sans-serif`;
      const tw = ctx.measureText(badgeText).width + 6 * invS;
      const th = 11 * invS;
      ctx.fillStyle = "rgba(13, 17, 23, 0.88)";
      ctx.strokeStyle = st.col;
      ctx.lineWidth = 0.9 * invS;
      ctx.fillRect(mx - tw * 0.5, my - th * 0.55, tw, th);
      ctx.strokeRect(mx - tw * 0.5, my - th * 0.55, tw, th);
      ctx.fillStyle = st.col;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(badgeText, mx, my);
    }
    ctx.restore();
  }
}

function renderGrid(forceRebuild = false) {
  if (!gridData) return;
  if (forceRebuild || staticDirty) rebuildStaticMap();
  const cEl = document.getElementById('gridCanvas'), ctx = cEl.getContext('2d');
  const W = cEl.width, H = cEl.height, N = gridData.size;
  syncMapDim();
  const cellW = mapDim / N, cellH = mapDim / N, invS = 1.0 / view.scale;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "rgb(8, 22, 68)";
  ctx.fillRect(0, 0, W, H);
  ctx.save();
  ctx.translate(view.panX, view.panY);
  ctx.scale(view.scale, view.scale);
  ctx.imageSmoothingEnabled = true;

  ctx.drawImage(baseMapCanvas, 0, 0, mapDim, mapDim);
  if (view.scale > 1.05 && hiValid) ctx.drawImage(offHi, lastRasterBounds.x0, lastRasterBounds.y0, lastRasterBounds.vw, lastRasterBounds.vh);

  ctx.strokeStyle = "rgba(125, 220, 255, 0.45)";
  ctx.lineWidth = 1.0 * invS;
  for (let r = 1; r < N - 1; r += 2) {
    for (let c = 1; c < N - 1; c += 2) {
      if (pVal('population', r, c) < 0.12 || pVal('elevation', r, c) <= 0.0) continue;
      const vx = pVal('migration_vx', r, c), vy = pVal('migration_vy', r, c), spd = Math.hypot(vx, vy);
      if (spd < 0.08) continue;
      const cx = (c + 0.5) * cellW, cy = (r + 0.5) * cellH, nx = vx / spd, ny = vy / spd;
      ctx.beginPath(); ctx.moveTo(cx - nx * cellW * 0.4, cy - ny * cellH * 0.4); ctx.lineTo(cx + nx * cellW * 0.5, cy + ny * cellH * 0.5); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx + nx * cellW * 0.5, cy + ny * cellH * 0.5); ctx.lineTo(cx + nx * cellW * 0.5 - (nx * 2.5 - ny * 1.5) * invS, cy + ny * cellH * 0.5 - (ny * 2.5 + nx * 1.5) * invS); ctx.stroke();
    }
  }

  if (gridData.lakes) {
    ctx.fillStyle = "rgba(25, 120, 200, 0.84)";
    for (const lk of gridData.lakes) {
      const lx = (lk.x + 0.5) * cellW, ly = (lk.y + 0.5) * cellH, rad = Math.max(1.8 * invS, lk.radius * cellW * 0.48);
      ctx.save(); ctx.translate(lx, ly); ctx.rotate(lk.angle || 0.0); ctx.beginPath();
      for (let k = 0; k < 14; k++) {
        const a = (k / 14) * Math.PI * 2, lobe = 1.0 + 0.20 * Math.sin(a * 2 + lk.x) + 0.12 * Math.cos(a * 3 - lk.y);
        if (k === 0) ctx.moveTo(Math.cos(a) * rad * 1.45 * lobe, Math.sin(a) * rad * 0.62 * lobe);
        else ctx.lineTo(Math.cos(a) * rad * 1.45 * lobe, Math.sin(a) * rad * 0.62 * lobe);
      }
      ctx.closePath(); ctx.fill(); ctx.restore();
    }
  }

  if (gridData.rivers) {
    ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "rgba(35, 140, 220, 0.85)";
    for (const path of gridData.rivers) {
      for (let i = 0; i < path.length - 1; i++) {
        const p0 = path[i], p1 = path[i + 1];
        ctx.beginPath(); ctx.moveTo((p0[0] + 0.5) * cellW, (p0[1] + 0.5) * cellH); ctx.lineTo((p1[0] + 0.5) * cellW, (p1[1] + 0.5) * cellH);
        ctx.lineWidth = Math.min(4.2, Math.max(0.75, Math.sqrt(p0[2] || 1.0) * 0.88)) * Math.pow(invS, 0.55); ctx.stroke();
      }
    }
  }

  if (gridData.landmarks) {
    const prio = { city: 0, lake: 1, river: 2, mountain: 3, village: 4, plain: 5, hill: 6 };
    const sortedLms = [...gridData.landmarks].sort((a, b) => (prio[a.feature_type] ?? 9) - (prio[b.feature_type] ?? 9));
    const placedBoxes = [];
    const tryDrawLabel = (txt, lx, ly, fontStr, colorStr) => {
      ctx.font = fontStr;
      const tw = ctx.measureText(txt).width + 6 * invS, th = 11 * invS;
      const box = { x0: lx - tw * 0.5, y0: ly - th, x1: lx + tw * 0.5, y1: ly + 2 * invS };
      for (const b of placedBoxes) if (box.x0 < b.x1 && box.x1 > b.x0 && box.y0 < b.y1 && box.y1 > b.y0) return;
      placedBoxes.push(box); ctx.fillStyle = colorStr; ctx.fillText(txt, lx, ly);
    };
    ctx.textAlign = "center";
    for (const lm of sortedLms) {
      const lx = (lm.x + 0.5) * cellW, ly = (lm.y + 0.5) * cellH;
      if (lm.feature_type === 'city') {
        ctx.fillStyle = "#ffd700"; ctx.shadowColor = "#ffd700"; ctx.shadowBlur = 5 * invS;
        ctx.beginPath(); ctx.arc(lx, ly, 3.6 * Math.pow(invS, 0.65), 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0;
        if (view.scale >= 1.4) tryDrawLabel(lm.name, lx, ly - 5.5 * Math.pow(invS, 0.7), `700 ${Math.max(2.6, 10.5 * invS)}px Segoe UI, sans-serif`, "#ffd700");
      } else if (lm.feature_type === 'village') {
        const sz = 3.0 * Math.pow(invS, 0.65);
        ctx.fillStyle = "#7ee787"; ctx.strokeStyle = "#0a0d12"; ctx.lineWidth = 0.8 * invS;
        ctx.fillRect(lx - sz * 0.5, ly - sz * 0.5, sz, sz); ctx.strokeRect(lx - sz * 0.5, ly - sz * 0.5, sz, sz);
        if (view.scale >= 2.1) tryDrawLabel(lm.name, lx, ly - 4.5 * Math.pow(invS, 0.7), `600 ${Math.max(2.4, 9.2 * invS)}px Segoe UI, sans-serif`, "#a5f3b0");
      } else if (lm.feature_type === 'mountain') {
        const mSz = 2.8 * Math.pow(invS, 0.65); ctx.fillStyle = "#f0f6fc";
        ctx.beginPath(); ctx.moveTo(lx, ly - mSz); ctx.lineTo(lx + mSz, ly + mSz * 0.8); ctx.lineTo(lx - mSz, ly + mSz * 0.8); ctx.closePath(); ctx.fill();
        if (view.scale >= 2.0) tryDrawLabel(lm.name, lx, ly - 4.5 * Math.pow(invS, 0.7), `600 ${Math.max(2.3, 8.8 * invS)}px Segoe UI, sans-serif`, "#e6edf3");
      } else if (lm.feature_type === 'hill') {
        ctx.fillStyle = "rgba(210, 153, 34, 0.85)"; ctx.beginPath(); ctx.arc(lx, ly, 1.6 * Math.pow(invS, 0.65), Math.PI, 0); ctx.fill();
        if (view.scale >= 2.6) tryDrawLabel(lm.name, lx, ly - 4.0 * Math.pow(invS, 0.7), `italic 500 ${Math.max(2.2, 8.5 * invS)}px Segoe UI, sans-serif`, "#e3b341");
      } else if (lm.feature_type === 'river' && view.scale >= 1.7) {
        tryDrawLabel(`~ ${lm.name}`, lx, ly, `italic 600 ${Math.max(2.4, 9.5 * invS)}px Segoe UI, sans-serif`, "#79c0ff");
      } else if (lm.feature_type === 'lake' && view.scale >= 1.6) {
        tryDrawLabel(lm.name, lx, ly - 3.5 * Math.pow(invS, 0.7), `italic 600 ${Math.max(2.4, 9.5 * invS)}px Segoe UI, sans-serif`, "#a5d6ff");
      } else if (lm.feature_type === 'plain' && view.scale >= 1.8) {
        tryDrawLabel(lm.name.toUpperCase(), lx, ly, `600 ${Math.max(2.4, 9.0 * invS)}px Segoe UI, sans-serif`, "rgba(180, 240, 190, 0.82)");
      }
    }
  }

  for (let i = cityFoundingPulses.length - 1; i >= 0; i--) {
    const p = cityFoundingPulses[i];
    ctx.strokeStyle = `rgba(255, 215, 0, ${p.alpha})`; ctx.lineWidth = 2.0 * invS;
    ctx.beginPath(); ctx.arc((p.x + 0.5) * cellW, (p.y + 0.5) * cellH, p.r * invS, 0, Math.PI * 2); ctx.stroke();
    p.r += 0.8; p.alpha -= 0.035; if (p.alpha <= 0.0) cityFoundingPulses.splice(i, 1);
  }

  drawTreatyLines(ctx, cellW, cellH, invS);

  // Float-precise probe reticle centered at (selectedX + 0.5, selectedY + 0.5)
  const rx = (selectedX + 0.5) * cellW, ry = (selectedY + 0.5) * cellH;
  const rArm = 5.5 * invS;
  ctx.strokeStyle = "#58a6ff"; ctx.lineWidth = 1.8 * invS;
  ctx.beginPath();
  ctx.arc(rx, ry, rArm * 0.75, 0, Math.PI * 2);
  ctx.moveTo(rx - rArm, ry); ctx.lineTo(rx + rArm, ry);
  ctx.moveTo(rx, ry - rArm); ctx.lineTo(rx, ry + rArm);
  ctx.stroke();

  if (probeRipple) {
    ctx.strokeStyle = `rgba(88, 166, 255, ${probeRipple.alpha})`; ctx.fillStyle = `rgba(88, 166, 255, ${probeRipple.alpha * 0.2})`; ctx.lineWidth = 2.0 * invS;
    ctx.beginPath(); ctx.arc((probeRipple.x + 0.5) * cellW, (probeRipple.y + 0.5) * cellH, probeRipple.r * invS, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    probeRipple.r += 1.6; probeRipple.alpha -= 0.055; if (probeRipple.alpha <= 0.0) probeRipple = null;
  }

  ctx.restore();
}

function getGridCoords(e) {
  const cEl = document.getElementById('gridCanvas'), rect = cEl.getBoundingClientRect();
  syncMapDim();
  const mx = (e.clientX - rect.left) * (cEl.width / rect.width), my = (e.clientY - rect.top) * (cEl.height / rect.height);
  const wx = (mx - view.panX) / ((mapDim / gridData.size) * view.scale), wy = (my - view.panY) / ((mapDim / gridData.size) * view.scale);
  return { x: Math.floor(Math.max(0, Math.min(gridData.size - 0.001, wx))), y: Math.floor(Math.max(0, Math.min(gridData.size - 0.001, wy))), wx, wy };
}

function animLoop() {
  if (staticDirty || probeRipple || cityFoundingPulses.length > 0) renderGrid();
  requestAnimationFrame(animLoop);
}

const canvas = document.getElementById('gridCanvas');
canvas.addEventListener('mousemove', e => {
  if (!gridData || (view.dragging && view.moved)) return;
  const { x, y, wx, wy } = getGridCoords(e);
  const elev = pVal('elevation', y, x), pop = pVal('population', y, x), temp = pVal('temperature', y, x);
  const hum = pVal('humidity', y, x), fauna = pVal('fauna', y, x), veg = pVal('vegetation', y, x);
  const infra = pVal('infrastructure', y, x), prest = pVal('prestige', y, x), perm = pVal('permeability', y, x);
  const scarc = pVal('scarcity', y, x);
  const hegId = Math.round(pVal('hegemony', y, x));

  if (hegId !== hoverHegId) {
    hoverHegId = hegId;
    const tMode = document.getElementById('treatyModeSelect');
    if (tMode && tMode.value === 'selected') renderGrid();
  }

  const tempTag = temp < 0.20 ? "Freezing Frost" : (temp < 0.45 ? "Cool" : (temp < 0.75 ? "Warm" : "Torrid Heat"));
  const stage = elev <= 0.0 ? "Open Ocean" : (infra >= 10.0 && pop >= 3.5 ? "Regional Metropolis" : (infra >= 2.4 && pop >= 1.15 ? "Walled Town / Port" : (infra >= 1.2 && pop >= 0.65 ? "Agrarian Village" : (pop >= 0.15 ? "Nomadic Camp / Station" : (pop >= 0.005 ? "Foraging Band" : (infra >= 1.2 ? "Abandoned Ruins" : "Unsettled Wilderness"))))));
  const realCitizens = (pop < 0.005 || elev <= 0.0) ? 0 : Math.max(25, Math.round(4200.0 * Math.pow(pop, 2.25) * (1.0 + 0.16 * infra)));
  const pol = (hegId >= 0 && gridData.polities) ? gridData.polities.find(p => p.id === hegId) : null;
  const instPct = Math.round((pol ? (pol.institutionalization ?? 0.25) : 0) * 100);
  const stdTag = pol && pol.standard_tier >= 2 ? "Imperial Standard" : (pol && pol.is_standardized ? "Standardized" : "Pre-Literate");
  const polContracts = (pol && gridData.contracts)
    ? gridData.contracts.filter(c => c.party_a === pol.id || c.party_b === pol.id).map(c => formatContractRole(c, pol.id))
    : [];

  const calTag = (pop < 0.005 || elev <= 0.0)
    ? "N/A"
    : (scarc > 0.65 ? "Severe Famine" : (scarc > 0.15 ? "Food Deficit" : (scarc > 0.02 ? "Tight Harvest" : "Surplus / Adequate")));

  safeSet('liveCoords', `(${wx.toFixed(1)}, ${wy.toFixed(1)})`);
  safeSet('liveBiome', elev <= 0.0 ? `Sea (Depth ${Math.round(Math.abs(elev) * 3800)}m)` : `Land (Alt ${elev.toFixed(2)})`);
  safeSet('liveTemp', `${temp.toFixed(2)} [${tempTag}]`);
  safeSet('liveHum', hum.toFixed(2));
  safeSet('liveFauna', fauna.toFixed(2));
  safeSet('liveSoil', veg > 0.4 ? "Fertile" : "Depleted / Arid");
  safeSet('liveStage', stage);
  safeSet('liveInfra', infra.toFixed(1));
  safeSet('liveCalories', calTag);
  safeSet('livePrestige', prest.toFixed(1));
  safeSet('liveDanger', perm < 0.15 ? "Contested Frontier [Active Conflict]" : "Secure / Open");
  safeSet('livePerm', perm.toFixed(2));
  safeSet('livePop', realCitizens === 0 ? "0 citizens" : `~${realCitizens.toLocaleString()} citizens`);
  safeSet('livePolity', pol ? pol.name : (hegId >= 0 ? `Territory #${hegId}` : "Unclaimed Territory"));
  safeSet('liveContract', (!pol || hegId < 0) ? "None (Ungoverned)" : `${pol.government_type} · ${instPct}% (${stdTag})`);
  safeSet('liveFocus', (!pol || !pol.dominant_focus) ? "-" : `${pol.dominant_focus} Focus`);
  safeSet('liveMilitia', (!pol || hegId < 0) ? "-" : `Power: ${(pol.militia_power ?? 1.0).toFixed(1)} | Strain: ${Math.round((pol.scarcity_pressure ?? 0) * 100)}%`);
  safeSet('liveContracts', (!pol || hegId < 0) ? "None" : (polContracts.length > 0 ? polContracts.slice(0, 3).join(' | ') : "No Active Treaties"));

  const migBox = document.getElementById('liveMigration');
  if (migBox) {
    if (pop < 0.005 || elev <= 0.0) migBox.innerText = 'None (Uninhabited)';
    else if (infra >= 4.0) migBox.innerText = 'Stationary Sedentary Population';
    else {
      const mvx = pVal('migration_vx', y, x), mvy = pVal('migration_vy', y, x), spd = Math.hypot(mvx, mvy);
      if (spd < 0.06) migBox.innerText = 'Stationary Settled Population';
      else {
        const dirs = ["East", "North-East", "North", "North-West", "West", "South-West", "South", "South-East"];
        const ang = (Math.atan2(-mvy, mvx) * 180.0 / Math.PI + 382.5) % 360.0;
        migBox.innerText = `Migrating ${dirs[Math.floor(ang / 45.0)]} (${(spd * 4.2).toFixed(1)} km/yr)\n${perm < 0.15 ? "Fleeing Conflict Front" : "Pastoral Grazing & Foraging"}`;
      }
    }
  }

  const aWrap = document.getElementById('liveAttentionBars');
  if (aWrap) {
    const cellA = pAttn(y, x), gNames = ["Matter (C)", "Life (A)", "Cohesion (V)", "Force (P)", "Velocity (D)", "Coordination (S)", "Horizon (E)"];
    aWrap.innerHTML = (pop >= 0.005 && elev > 0.0)
      ? cellA.map((val, i) => `<div class="bar-row"><span class="bar-label">${gNames[i]}:</span><div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, (val / 2.5) * 100)}%;"></div></div><span style="width:28px; font-weight:bold; text-align:right; font-size:0.7rem;">${val.toFixed(2)}</span></div>`).join('')
      : '<div style="color:#8b949e; font-size:0.7rem;">Pristine Wilderness (Zero human presence).</div>';
  }

  const fWrap = document.getElementById('liveFocusBars');
  if (fWrap) {
    fWrap.innerHTML = (pol && pol.focuses && Object.keys(pol.focuses).length > 0)
      ? Object.entries(pol.focuses).map(([fName, fVal]) => `<div class="bar-row"><span class="bar-label">${fName}:</span><div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, Math.round(fVal * 100))}%; background:#f2cc60;"></div></div><span style="width:28px; font-weight:bold; text-align:right; font-size:0.7rem;">${Math.round(fVal * 100)}%</span></div>`).join('')
      : '<div style="color:#8b949e; font-size:0.7rem;">No sovereign societal focus.</div>';
  }

  if (gridData.landmarks) {
    const hit = gridData.landmarks.find(lm => Math.hypot(lm.x + 0.5 - wx, lm.y + 0.5 - wy) < (1.5 / Math.sqrt(view.scale)));
    if (hit) { safeSet('coordDisplay', `[${hit.feature_type.toUpperCase()}] ${hit.name} — «${hit.gloss}» | Temp: ${temp.toFixed(2)} (${tempTag}) | Fauna: ${fauna.toFixed(2)}`); return; }
  }
  safeSet('coordDisplay', elev <= 0.0 ? `Cell: (${x}, ${y}) | SEA | Temp: ${temp.toFixed(2)} (${tempTag})` : (pop < 0.005 ? `Cell: (${x}, ${y}) | WILDERNESS | Temp: ${temp.toFixed(2)} (${tempTag}) | Fauna: ${fauna.toFixed(2)}` : `Cell: (${x}, ${y}) | ${stage.toUpperCase()} | Pop: ~${realCitizens.toLocaleString()} | Temp: ${temp.toFixed(2)}`));
});

canvas.addEventListener('mouseleave', () => {
  if (hoverHegId !== -1) {
    hoverHegId = -1;
    const tMode = document.getElementById('treatyModeSelect');
    if (tMode && tMode.value === 'selected') renderGrid();
  }
});

canvas.addEventListener('wheel', e => {
  if (!gridData) return; e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (canvas.width / rect.width), my = (e.clientY - rect.top) * (canvas.height / rect.height);
  const newScale = Math.max(1.0, Math.min(10.0, view.scale * (e.deltaY < 0 ? 1.20 : 1.0 / 1.20)));
  const ratio = newScale / view.scale;
  view.panX = mx - (mx - view.panX) * ratio; view.panY = my - (my - view.panY) * ratio; view.scale = newScale;
  clampPan(); renderGrid(); scheduleZoomRaster();
}, { passive: false });

canvas.addEventListener('mousedown', e => { if (gridData) { view.dragging = true; view.moved = false; view.lastMX = e.clientX; view.lastMY = e.clientY; } });
window.addEventListener('mousemove', e => {
  if (!view.dragging) return;
  const dx = e.clientX - view.lastMX, dy = e.clientY - view.lastMY;
  if (Math.hypot(dx, dy) > 3) view.moved = true;
  if (view.moved) {
    const rect = canvas.getBoundingClientRect();
    view.panX += dx * (canvas.width / rect.width); view.panY += dy * (canvas.height / rect.height);
    view.lastMX = e.clientX; view.lastMY = e.clientY;
    clampPan(); renderGrid(); scheduleZoomRaster();
  }
});
window.addEventListener('mouseup', e => {
  if (!view.dragging) return;
  view.dragging = false;
  if (!view.moved && e.target === canvas && gridData) {
    const { wx, wy } = getGridCoords(e);
    const probeX = Math.max(0, Math.min(gridData.size - 1, wx - 0.5));
    const probeY = Math.max(0, Math.min(gridData.size - 1, wy - 0.5));
    queryProbe(probeX, probeY);
  }
});
canvas.addEventListener('dblclick', () => resetZoom());

const mapBox = document.querySelector('.map-container');
const resizeCanvasToFit = () => {
  const w = Math.max(320, mapBox.clientWidth), h = Math.max(320, mapBox.clientHeight);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h; syncMapDim();
    if (view.scale === 1.0) { view.panX = (w - mapDim) * 0.5; view.panY = (h - mapDim) * 0.5; }
    clampPan(); staticDirty = true; if (gridData) renderGrid(true);
  }
};
new ResizeObserver(resizeCanvasToFit).observe(mapBox);
resizeCanvasToFit();

fetchState().then(() => { queryProbe(32, 32); requestAnimationFrame(animLoop); });