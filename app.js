// app.js — Simulation State, Binary Frame Parsing, Audio, Probe Inspector & Lexicon UI

let gridData = null;
let selectedX = 32, selectedY = 32;
let isPlaying = false;
let currentLexicon = [];
let currentPosFilter = 'ALL';
let probeRipple = null;
let cityFoundingPulses = [];
let smoothedFps = 0;
let staticDirty = true;

const PLANE = {
  elevation: 0, population: 1, migration_vx: 2, migration_vy: 3,
  infrastructure: 4, prestige: 5, humidity: 6, temperature: 7,
  vegetation: 8, fauna: 9, permeability: 10, complexity: 11,
  head_directionality: 12, synthesis_index: 13, hegemony: 14,
  hegemony_strength: 15, attention0: 16, scarcity: 23
};

function playWordAudio(wordId) {
  if (!gridData) return;
  playAudioUrl(`/api/audio?x=${selectedX}&y=${selectedY}&word_id=${wordId}&epoch=${gridData.epoch || 0}`);
}

function playPhonemeAudio(phoneme) {
  playAudioUrl(`/api/audio?phoneme=${encodeURIComponent(phoneme)}`);
}

function playHistoryAudio(wordId, stageIdx) {
  if (!gridData) return;
  playAudioUrl(`/api/audio?x=${selectedX}&y=${selectedY}&word_id=${wordId}&stage_idx=${stageIdx}&epoch=${gridData.epoch || 0}`);
}

function playAudioUrl(url) {
  try { new Audio(url).play().catch(e => console.warn("Audio play prevented:", e)); }
  catch (e) { console.error("Audio playback error:", e); }
}

function parseBinaryFrame(buf) {
  const view = new DataView(buf);
  const jsonLen = view.getUint32(0, true);
  const headerBytes = new Uint8Array(buf, 4, jsonLen);
  const meta = JSON.parse(new TextDecoder().decode(headerBytes));
  const pad = (-jsonLen) & 3;
  meta.planes = new Float32Array(buf, 4 + jsonLen + pad);
  return meta;
}

function pVal(name, r, c) {
  const N = gridData.size;
  const ri = Math.max(0, Math.min(N - 1, Math.round(r)));
  const ci = Math.max(0, Math.min(N - 1, Math.round(c)));
  if (gridData.planes) return gridData.planes[(PLANE[name] * N + ri) * N + ci];
  return gridData[name][ri][ci];
}

function pAttn(r, c) {
  const N = gridData.size;
  const ri = Math.max(0, Math.min(N - 1, Math.round(r)));
  const ci = Math.max(0, Math.min(N - 1, Math.round(c)));
  if (gridData.planes) {
    const idx = ri * N + ci, NN = N * N, p = gridData.planes;
    return [p[16 * NN + idx], p[17 * NN + idx], p[18 * NN + idx], p[19 * NN + idx], p[20 * NN + idx], p[21 * NN + idx], p[22 * NN + idx]];
  }
  return gridData.attention[ri][ci];
}

function formatContractRole(c, polId) {
  const rem = (c.remaining !== undefined) ? ` (${c.remaining}ep)` : '';
  if (c.kind === 'Tributary Vassalage') {
    return c.party_a === polId
      ? `Suzerain of ${c.party_b_name}${rem}`
      : `Vassal to ${c.party_a_name}${rem}`;
  }
  if (c.kind === 'War') {
    return c.party_a === polId
      ? `War (Attacking) vs ${c.party_b_name}${rem}`
      : `War (Defending) vs ${c.party_a_name}${rem}`;
  }
  const other = c.party_a === polId ? c.party_b_name : c.party_a_name;
  return `${c.kind} w/ ${other}${rem}`;
}

function safeSet(id, text) {
  const el = document.getElementById(id);
  if (el) el.innerText = text;
}

async function fetchState() {
  try {
    const res = await fetch('/api/state_bin');
    gridData = parseBinaryFrame(await res.arrayBuffer());
    handleNewCityEvents(gridData.new_city_events);
    staticDirty = true;
    updateUI();
    renderGrid(true);
  } catch (e) {
    safeSet('tickerDisplay', 'Error connecting to backend: ' + e);
  }
}

async function stepSim(epochs = 1) {
  try {
    const t0 = performance.now();
    const res = await fetch('/api/step_bin', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epochs })
    });
    gridData = parseBinaryFrame(await res.arrayBuffer());
    const dt = Math.max(1, performance.now() - t0);
    const instFps = (epochs * 1000) / dt;
    smoothedFps = smoothedFps ? (0.85 * smoothedFps + 0.15 * instFps) : instFps;
    handleNewCityEvents(gridData.new_city_events);
    staticDirty = true;
    updateUI();
    renderGrid(true);
  } catch (e) {
    safeSet('tickerDisplay', 'Error stepping simulation: ' + e);
  }
}

function handleNewCityEvents(events) {
  if (!events || events.length === 0) return;
  for (const ev of events) {
    cityFoundingPulses.push({ x: ev.x, y: ev.y, r: 2.0, alpha: 1.0, name: ev.name });
  }
}

async function queryProbe(x, y) {
  selectedX = Math.round(x * 100) / 100;
  selectedY = Math.round(y * 100) / 100;
  probeRipple = { x: selectedX, y: selectedY, r: 2.0, alpha: 1.0 };
  renderGrid();
  const inspector = document.getElementById('inspectorBody');
  if (inspector) inspector.classList.add('is-loading');
  try {
    const res = await fetch('/api/probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ x: selectedX, y: selectedY })
    });
    renderProbeData(await res.json());
    document.querySelectorAll('.card').forEach(c => {
      c.classList.remove('evoke-pulse');
      void c.offsetWidth;
      c.classList.add('evoke-pulse');
    });
  } catch (e) {
    console.error("Probe error:", e);
  } finally {
    if (inspector) inspector.classList.remove('is-loading');
  }
}

async function playLoop() {
  while (isPlaying) {
    await stepSim(1);
    await new Promise(r => requestAnimationFrame(r));
  }
}

function togglePlay() {
  isPlaying = !isPlaying;
  const btn = document.getElementById('playBtn');
  if (isPlaying) {
    btn.innerText = "❚❚ Pause";
    btn.classList.add("pause");
    playLoop();
  } else {
    btn.innerText = "▶ Play";
    btn.classList.remove("pause");
  }
}

function updateUI() {
  if (!gridData) return;
  const fpsStr = smoothedFps > 0 ? ` (${smoothedFps.toFixed(1)} ep/s)` : '';
  safeSet('epochDisplay', `Epoch: ${gridData.epoch}${fpsStr}`);
  if (gridData.events && gridData.events.length > 0) {
    safeSet('tickerDisplay', `Latest: ${gridData.events[gridData.events.length - 1]}`);
  }
}

function renderProbeData(d) {
  if (!d || !d.coordinates) return;
  const marineView = document.getElementById('marineView'), wildernessView = document.getElementById('wildernessView');
  const landView = document.getElementById('landView'), intellRow = document.getElementById('intellRow');
  safeSet('probeCoords', `(${d.coordinates[0]}, ${d.coordinates[1]})`);
  safeSet('probeStatusTag', `Epoch ${d.epoch}`);

  if (d.is_water) {
    safeSet('probeTitle', d.dialect_name); safeSet('probePolity', 'None (Open Waters)'); safeSet('probePolityEtym', '-');
    safeSet('probeGeo', `Depth: ${d.geography.depth_meters.toLocaleString()} m`); safeSet('probePop', '0 citizens (Submerged)');
    if (marineView) marineView.style.display = 'block'; if (wildernessView) wildernessView.style.display = 'none';
    if (landView) landView.style.display = 'none'; if (intellRow) intellRow.style.display = 'none';
    return;
  }
  if (d.is_uninhabited) {
    safeSet('probeTitle', d.dialect_name); safeSet('probePolity', 'Unclaimed Territory'); safeSet('probePolityEtym', 'Wilderness');
    safeSet('probeGeo', `Alt: ${d.geography.elevation.toFixed(2)} | Hum: ${d.geography.humidity.toFixed(2)} | Temp: ${d.geography.temperature.toFixed(2)} | Fauna: ${d.geography.fauna.toFixed(2)}`);
    safeSet('probePop', '0 citizens (Unsettled)');
    if (marineView) marineView.style.display = 'none'; if (wildernessView) wildernessView.style.display = 'block';
    if (landView) landView.style.display = 'none'; if (intellRow) intellRow.style.display = 'none';
    return;
  }

  if (marineView) marineView.style.display = 'none'; if (wildernessView) wildernessView.style.display = 'none';
  if (landView) landView.style.display = 'flex'; if (intellRow) intellRow.style.display = 'flex';
  safeSet('probeTitle', `${d.dialect_name}`);

  const pol = d.polity || {};
  const capTag = pol.is_capital ? ' ★ [Seat]' : '';
  const focusNote = pol.dominant_focus && pol.dominant_focus !== "None" ? ` · ${pol.government_type} [${pol.dominant_focus}]` : '';
  const cList = (pol.contracts || []).map(c => formatContractRole(c, pol.dominant_id));
  safeSet('probePolity', pol.dominant_id >= 0 ? `${pol.name}${focusNote} (${pol.control_percentage || 0}%)${capTag}` : "Unclaimed Territory");
  safeSet('probePolityEtym', `«${pol.literal_meaning || 'Autochthonous Territory'}»`);
  safeSet('probeGeo', `Alt: ${d.geography.elevation.toFixed(2)} | Hum: ${d.geography.humidity.toFixed(2)} | Temp: ${d.geography.temperature.toFixed(2)} | Fauna: ${d.geography.fauna.toFixed(2)}`);
  safeSet('probePop', `${d.demographics.population.toLocaleString()} citizens`);
  safeSet('probeIntell', `${(d.cradle_intelligibility * 100).toFixed(1)}%`);
  safeSet('probeContracts', cList.length > 0 ? cList.slice(0, 3).join(' | ') : 'None (Autonomous)');

  const lmList = document.getElementById('landmarkList');
  if (lmList) {
    const lms = d.geography.nearby_landmarks || [];
    const lmBadgeMap = { city: 'badge-city', village: 'badge-village', mountain: 'badge-mount', river: 'badge-river', lake: 'badge-lake', hill: 'badge-hill', plain: 'badge-plain' };
    lmList.innerHTML = lms.length > 0 ? lms.map(lm => `
      <div class="landmark-row" style="flex-direction:column; align-items:stretch;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <div>
            <span class="badge ${lmBadgeMap[lm.feature_type] || 'badge-mount'}">${lm.feature_type.toUpperCase()}</span>
            <span style="color:#7ee787; font-weight:bold; margin-left:4px;">${lm.name}</span>
            <span style="color:#f2cc60; font-size:0.7rem; margin-left:4px;">«${lm.gloss}»</span>
          </div>
          <span style="font-size:0.65rem; color:#8b949e;">${lm.distance_km} km</span>
        </div>
        ${lm.etymology ? `<div style="font-size:0.65rem; color:#8b949e; margin-top:2px;">${lm.etymology}</div>` : ''}
      </div>`).join('') : '<span style="color:#8b949e; font-size:0.75rem;">No permanent landmarks within 250 km.</span>';
  }

  const onoWrap = document.getElementById('onomasticsList');
  if (onoWrap) {
    const ono = d.onomastics || {}, items = [];
    if (ono.ruler) items.push({ tag: ono.ruler.title.toUpperCase(), cls: 'badge-super', obj: ono.ruler });
    (ono.pantheon || []).forEach(g => items.push({ tag: `DEITY · ${g.title}`, cls: 'badge-part', obj: g }));
    (ono.creatures || []).forEach(c => items.push({ tag: `MYTH · ${c.title}`, cls: 'badge-verb', obj: c }));
    onoWrap.innerHTML = items.length > 0 ? items.map(it => `
      <div class="landmark-row" style="flex-direction:column; align-items:stretch;">
        <div><span class="badge ${it.cls}">${it.tag}</span><span style="color:#7ee787; font-weight:bold; margin-left:4px;">${it.obj.name}</span><span style="color:#f2cc60; font-size:0.7rem; margin-left:4px;">«${it.obj.gloss}»</span></div>
        ${it.obj.etymology ? `<div style="font-size:0.65rem; color:#8b949e; margin-top:2px;">${it.obj.etymology}</div>` : ''}
      </div>`).join('') : '<span style="color:#8b949e; font-size:0.75rem;">Unorganized frontier folklore.</span>';
  }

  safeSet('probeOrder', `${d.typology.word_order} [${d.typology.alignment}]`);
  safeSet('probeStrategy', `${d.typology.morphological_strategy} (S_idx: ${d.typology.synthesis_index.toFixed(2)}, σ: ${d.typology.syllable_complexity.toFixed(2)})`);
  safeSet('probeArticleNumber', `${d.typology.article_system} | ${d.typology.number_system}`);
  safeSet('probeRadix', `${d.typology.numeral_radix || 'Decimal (Base-10)'}`);
  safeSet('probeClasses', (d.typology.noun_classes && d.typology.noun_classes.length > 0) ? d.typology.noun_classes.join(', ') : 'None (Common / Dissolved)');

  const toneDeck = document.getElementById('toneDeck'), toneList = document.getElementById('probeTonesList'), tonePairs = document.getElementById('probeTonePairs');
  if (d.phonology.has_tones && d.phonology.tone_inventory && d.phonology.tone_inventory.length > 0) {
    if (toneDeck) toneDeck.style.display = 'block';
    if (toneList) toneList.innerHTML = d.phonology.tone_inventory.map(t => `<span class="tag-tone">${t.symbol} <span style="font-size:0.68rem; color:#e0e6ed; font-weight:normal;">${t.name}</span></span>`).join('');
    if (tonePairs) {
      tonePairs.innerHTML = (d.phonology.minimal_tone_pairs && d.phonology.minimal_tone_pairs.length > 0)
        ? d.phonology.minimal_tone_pairs.map(pair => `<div class="tone-pair-row"><span style="color:#8b949e; font-size:0.7rem;">Segmental base: /*${pair.base}/</span><div style="display:flex; gap:10px; margin-top:2px;">${pair.variants.map(v => `<span style="color:#7ee787; font-weight:bold;">/${v.form}/ <span style="color:#f2cc60; font-weight:normal;">«${v.gloss}»</span></span>`).join('  |  ')}</div></div>`).join('')
        : '<span style="color:#8b949e; font-size:0.7rem;">Tone is phonemic across roots; minimal pair collision threshold not yet crossed.</span>';
    }
  } else if (toneDeck) { toneDeck.style.display = 'none'; }

  if (d.numerals) safeSet('probeNumerals', Object.entries(d.numerals).slice(0, 8).map(([num, word]) => `${num}:${word}`).join('  '));

  const nTitle = document.getElementById('nounTitle'), nTable = document.getElementById('nounTable');
  if (nTitle && d.noun_paradigm) nTitle.innerText = d.noun_paradigm.title_display;
  if (nTable && d.noun_paradigm && d.noun_paradigm.table) {
    nTable.innerHTML = '<tr><th>Case / Number</th><th>Form</th></tr>' + Object.entries(d.noun_paradigm.table).map(([k, v]) => `<tr><td>${k}</td><td style="color:#7ee787; font-weight:bold;">${v}</td></tr>`).join('');
  }

  const vTitle = document.getElementById('verbTitle'), vTable = document.getElementById('verbTable');
  if (vTitle && d.verb_paradigm) vTitle.innerText = d.verb_paradigm.title_display;
  if (vTable && d.verb_paradigm && d.verb_paradigm.table) {
    vTable.innerHTML = '<tr><th>TAM / Agreement</th><th>Form</th></tr>' + Object.entries(d.verb_paradigm.table).map(([k, v]) => `<tr><td>${k}</td><td style="color:#58a6ff; font-weight:bold;">${v}</td></tr>`).join('');
  }

  safeSet('phonemeCountBadge', `${d.phonology.total_phonemes} Phonemes`);
  document.getElementById('probeVowels').innerHTML = d.phonology.vowels.map(v => `<span class="tag" onclick="playPhonemeAudio('${v}')" title="Click to hear vowel">/${v}/ 🔊</span>`).join('');
  document.getElementById('probeConsonants').innerHTML = d.phonology.consonants.map(c => {
    const tagClass = c.includes('ʼ') ? "tag-ejective" : (['ɓ', 'ɗ', 'ɠ', 'ʄ'].includes(c) ? "tag-implosive" : (c.includes('ˁ') ? "tag-emphatic" : "tag"));
    return `<span class="${tagClass}" onclick="playPhonemeAudio('${c}')" title="Click to hear consonant">/${c}/ 🔊</span>`;
  }).join('');

  currentLexicon = d.lexicon || [];
  const totalV = d.vocabulary_stats ? d.vocabulary_stats.total_lexicon_size : currentLexicon.length;
  safeSet('totalVocabCount', `${totalV.toLocaleString()} (${currentLexicon.length} shown)`);
  filterLexicon();
}

function setPosFilter(pos, btn) {
  currentPosFilter = pos;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  filterLexicon();
}

function getBadgeClass(pos) {
  return pos === "Noun" ? "badge-noun" : (pos === "Verb" ? "badge-verb" : (pos === "Adjective" ? "badge-adj" : "badge-part"));
}

function showHistory(wordId) {
  const w = currentLexicon.find(item => item.id === wordId);
  if (!w || !w.history) return;
  document.getElementById('histWordTitle').innerText = `/${w.form}/`;
  document.getElementById('histWordGloss').innerText = `«${w.gloss}»`;
  document.getElementById('histTimeline').innerHTML = w.history.map(h => `
    <div class="history-node">
      <div>
        <div style="display:flex; align-items:baseline; gap:6px;">
          <span style="color:#7ee787; font-weight:bold; font-size:0.9rem;">/${h.form}/</span>
          <button class="audio-btn" onclick="playHistoryAudio(${w.id}, ${h.stage_idx})" title="Listen to this epoch">🔊</button>
        </div>
        <span style="font-size:0.7rem; color:#8b949e;">${h.event}</span>
      </div>
      <span class="snapshot-tag">Epoch ${h.epoch}</span>
    </div>`).join('');
  document.getElementById('historyModal').style.display = 'flex';
}

function closeHistoryModal() { document.getElementById('historyModal').style.display = 'none'; }

function renderLexiconList(list) {
  const lWrap = document.getElementById('probeLexicon');
  if (!lWrap) return;
  if (!list || list.length === 0) { lWrap.innerHTML = '<div style="color:#8b949e; padding:8px;">No matching words found.</div>'; return; }
  lWrap.innerHTML = list.map(w => {
    const hasCls = w.grammar_info && w.grammar_info.class;
    const isVerb = w.pos === "Verb";
    const isSuper = w.stratification && w.stratification.includes("Superstrate");
    const isLoan = Boolean(w.is_loanword);
    const isTaboo = Boolean(w.is_taboo_coinage);
    const isClassical = w.stratification && w.stratification.includes("Classical");
    const isArchaic = Boolean(w.is_archaic);
    const isVirt = Boolean(w.is_virtual);
    const shownForm = w.citation_form || w.form;
    return `
      <div class="word-item">
        <div class="word-main">
          <button class="audio-btn" onclick="playWordAudio(${w.id})" title="Click to listen">🔊</button>
          <span style="color:#7ee787; font-weight:bold; font-size:0.85rem; cursor:pointer;" onclick="playWordAudio(${w.id})" title="Click to listen">/${shownForm}/</span>
          <span style="color:#f2cc60; font-weight:500;">«${w.gloss}»</span>
          <span class="badge ${getBadgeClass(w.pos)}">${w.pos}</span>
          ${hasCls ? `<span class="badge badge-cls">${w.grammar_info.class}</span>` : ''}
          ${w.is_doublet ? `<span class="badge" style="background:#2d2028; color:#f778ba;">DOUBLET</span>` : ''}
          ${isTaboo ? `<span class="badge" style="background:#381c36; color:#f778ba; border:1px solid #bc8cff;" title="${w.taboo_reason}">SHIBBOLETH</span>` : ''}
          ${isLoan ? `<span class="badge" style="background:#1c2d42; color:#79c0ff; border:1px solid #388bfd;" title="${w.stratification}">LOAN</span>` : ''}
          ${isClassical ? `<span class="badge" style="background:#38261a; color:#ffa657; border:1px solid #8a4b08;">CLASSICAL</span>` : ''}
          ${isSuper ? `<span class="badge badge-super">SUPERSTRATE</span>` : ''}
          ${isArchaic ? `<span class="badge" style="background:#2b2323; color:#f85149; border:1px solid #6e2b2b;">ARCHAIC</span>` : ''}
          ${isVerb ? `<span class="badge badge-inf">INF</span>` : ''}
          ${isVirt ? `<span class="badge" style="background:#1c2924; color:#56d364; border:1px solid #2ea043;">DERIVED</span>` : ''}
        </div>
        <div class="word-meta">
          <div style="display:flex; gap:4px; align-items:center;">
            <span style="font-size:0.65rem; color:#6e7681;">Root: /${w.root_form || w.plain}/</span>
            <button class="history-btn" onclick="showHistory(${w.id})" title="View diachronic evolution tree">📜 History</button>
          </div>
          <span style="font-size:0.65rem; color:#6e7681;">U: ${w.usage_frequency ?? 1.0} | ${w.energy_cost} J</span>
        </div>
      </div>`;
  }).join('');
}

function filterLexicon() {
  const q = (document.getElementById('lexiconSearch').value || '').toLowerCase().trim();
  let list = currentLexicon;
  if (currentPosFilter !== 'ALL') list = list.filter(w => w.pos === currentPosFilter);
  if (q) list = list.filter(w => (w.form && w.form.toLowerCase().includes(q)) || (w.gloss && w.gloss.toLowerCase().includes(q)) || (w.root_form && w.root_form.toLowerCase().includes(q)));
  renderLexiconList(list);
}