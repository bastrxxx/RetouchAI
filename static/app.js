/* RetouchAI editor — vanilla JS */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clone = (o) => JSON.parse(JSON.stringify(o));
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };
const ICON_CHECK = '<svg viewBox="0 0 24 24"><path d="M5 12l5 5 9-10"/></svg>';
const ICON_X = '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>';
const ICON_CHEV = '<svg class="chev" viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg>';

/* ------------------------------------------------------------------ cấu hình công cụ */
// [key, nhãn, min, max, step, kiểu track]
const TOOLS = {
  portrait: [
    { id: "blemish", title: "Xoá khuyết điểm", keys: [["blemish", "Mụn & khuyết điểm"]] },
    { id: "skin", title: "Da", keys: [["smooth", "Làm mịn da"], ["texture", "Giữ texture"], ["even_tone", "Đều màu da"], ["brighten", "Sáng da"], ["rosy", "Hồng hào"]] },
    { id: "eyes", title: "Mắt", keys: [["dark_circles", "Quầng thâm & bọng mắt"], ["eye_brighten", "Sáng mắt"], ["eyes", "Mắt to"]] },
    { id: "mouth", title: "Răng & môi", keys: [["teeth_whiten", "Trắng răng"], ["lips", "Son môi"]] },
    { id: "shape", title: "Khuôn mặt", keys: [["slim", "Thon mặt"], ["chin", "Cằm", -1, 1], ["nose", "Thon mũi"]] },
  ],
  color: [
    { id: "wb", title: "Cân bằng trắng", keys: [["temperature", "Nhiệt độ", -100, 100, 1, "temp"], ["tint", "Tông màu", -100, 100, 1, "tint"]] },
    { id: "light", title: "Tông sáng", keys: [["exposure", "Phơi sáng", -5, 5, 0.05], ["contrast", "Tương phản", -100, 100, 1], ["highlights", "Vùng sáng", -100, 100, 1], ["shadows", "Vùng tối", -100, 100, 1], ["whites", "Trắng", -100, 100, 1], ["blacks", "Đen", -100, 100, 1]] },
    { id: "presence", title: "Hiện diện", keys: [["texture_amt", "Texture", -100, 100, 1], ["clarity", "Độ rõ (Clarity)", -100, 100, 1], ["dehaze", "Khử sương (Dehaze)", -100, 100, 1], ["vibrance", "Độ tươi", -100, 100, 1], ["saturation", "Bão hoà", -100, 100, 1]] },
    { id: "curve", title: "Đường cong tông màu", custom: "curve", keys: [["curve"]] },
    { id: "hsl", title: "Pha trộn màu (HSL)", custom: "hsl", keys: ["hue", "sat", "lum"].flatMap((p) => ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"].map((b) => [`${p}_${b}`])) },
    { id: "grading", title: "Chỉnh màu (Color Grading)", custom: "grading", keys: ["shadow", "mid", "high", "global"].flatMap((z) => ["hue", "sat", "lum"].map((c) => [`cg_${z}_${c}`])).concat([["cg_blend"], ["cg_balance"]]) },
    { id: "detail", title: "Chi tiết", keys: [["sharpen", "Làm nét", 0, 150, 1], ["sharpen_radius", "Bán kính làm nét", 0.5, 3, 0.1], ["noise", "Khử nhiễu", 0, 100, 1], ["color_noise", "Khử nhiễu màu", 0, 100, 1]] },
    { id: "effects", title: "Hiệu ứng", keys: [["vignette", "Vignette", -100, 100, 1], ["vignette_mid", "Điểm giữa", 0, 100, 1], ["vignette_feather", "Độ mềm", 0, 100, 1], ["grain", "Hạt film", 0, 100, 1], ["grain_size", "Cỡ hạt", 0, 100, 1]] },
  ],
};
const BG_KEYS = ["bg_mode", "bg_color", "bg_blur", "bg_model", "bg_image_id", "hair_fix"];
const PORTRAIT_KEYS = TOOLS.portrait.flatMap((s) => s.keys.map((k) => k[0]));
const COLOR_KEYS = TOOLS.color.flatMap((s) => s.keys.map((k) => k[0]));
const BANDS = [["red", "Đỏ", 0], ["orange", "Cam", 30], ["yellow", "Vàng", 60], ["green", "Lục", 120], ["aqua", "Ngọc", 180], ["blue", "Lam", 240], ["purple", "Tím", 280], ["magenta", "Hồng", 320]];
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const SYNC_GROUPS = [
  { id: "skin", label: "Da & khuyết điểm", keys: ["blemish", "smooth", "texture", "even_tone", "brighten", "rosy"] },
  { id: "eyes", label: "Mắt, răng & môi", keys: ["dark_circles", "eye_brighten", "teeth_whiten", "lips"] },
  { id: "shape", label: "Khuôn mặt", keys: ["slim", "chin", "nose", "eyes"] },
  { id: "color", label: "Màu cơ bản", keys: COLOR_KEYS },
  { id: "bg", label: "Nền", keys: BG_KEYS },
  { id: "restore", label: "Phục hồi AI", keys: ["mx_tasks", "cf_amount", "cf_fidelity"] },
  { id: "aicolor", label: "Màu AI & ảnh mẫu", keys: ["auto_color", "auto_expert", "ref_id", "ref_method", "ref_amount", "ref_keep_luma", "ref_skin"] },
  { id: "upscale", label: "Upscale AI", keys: ["upscale", "up_engine", "up_mode", "up_face"] },
];

const BUILTIN = [
  { name: "Tự nhiên", c: "#5b8def", s: { smooth: .45, texture: .8, blemish: .6, even_tone: .25, dark_circles: .4 } },
  { name: "Studio", c: "#7a6cf0", s: { smooth: .6, texture: .65, blemish: .8, even_tone: .4, brighten: .1, dark_circles: .6, eye_brighten: .3, teeth_whiten: .4, contrast: 10, vibrance: 10 } },
  { name: "Cưới", c: "#e58aa8", s: { smooth: .7, texture: .55, blemish: .8, even_tone: .45, brighten: .15, rosy: .25, dark_circles: .6, eye_brighten: .3, teeth_whiten: .5, lips: .2, slim: .2, temperature: 8, highlights: -20, shadows: 15, vibrance: 12 } },
  { name: "Kỷ yếu", c: "#36b7a0", s: { smooth: .6, texture: .6, blemish: .9, even_tone: .4, brighten: .2, dark_circles: .5, teeth_whiten: .4, exposure: .1, vibrance: 10 } },
  { name: "Beauty", c: "#f08a5d", s: { smooth: .85, texture: .4, blemish: 1, even_tone: .6, brighten: .25, rosy: .35, dark_circles: .8, eye_brighten: .5, teeth_whiten: .6, lips: .35, slim: .35, eyes: .25, nose: .2 } },
  { name: "Nam giới", c: "#4a5568", s: { smooth: .3, texture: .9, blemish: .6, even_tone: .2, dark_circles: .4, contrast: 12 } },
  { name: "Ảnh thẻ", c: "#94a3b8", s: { smooth: .5, texture: .7, blemish: .8, even_tone: .4, dark_circles: .5, bg_mode: "color", bg_color: "#ffffff" } },
  { name: "Điện ảnh", c: "#2b6777", s: { temperature: -6, contrast: 12, highlights: -30, shadows: 15, clarity: 10, saturation: -10, curve: { rgb: [[0, 14], [70, 60], [190, 202], [255, 246]], r: [[0, 0], [255, 255]], g: [[0, 0], [255, 255]], b: [[0, 0], [255, 255]] }, cg_shadow_hue: 195, cg_shadow_sat: 35, cg_high_hue: 38, cg_high_sat: 28, vignette: -20 } },
  { name: "Film ấm", c: "#c08a3e", s: { temperature: 14, contrast: -6, highlights: -20, shadows: 18, saturation: -8, hue_green: -20, sat_green: -30, curve: { rgb: [[0, 26], [128, 132], [255, 240]], r: [[0, 0], [255, 255]], g: [[0, 0], [255, 255]], b: [[0, 8], [255, 245]] }, cg_high_hue: 40, cg_high_sat: 20, cg_shadow_hue: 25, cg_shadow_sat: 12, grain: 25 } },
];

const BG_MODES = [
  ["keep", "Gốc", '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 16l5-5 4 4 3-3 6 6"/></svg>'],
  ["transparent", "Xoá nền", '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2" stroke-dasharray="3 3"/><circle cx="12" cy="11" r="3"/></svg>'],
  ["color", "Màu trơn", '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2" fill="currentColor" opacity=".35"/><circle cx="12" cy="11" r="3"/></svg>'],
  ["blur", "Xoá phông", '<svg viewBox="0 0 24 24"><circle cx="6" cy="8" r="2"/><circle cx="18" cy="7" r="3"/><circle cx="17" cy="17" r="2"/><circle cx="9" cy="15" r="3"/></svg>'],
  ["image", "Ảnh nền", '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/><path d="M21 15l-5-5L5 20"/></svg>'],
];
const SWATCHES = ["#ffffff", "#ececec", "#c8c8c8", "#1f1f1f", "#2f6fdf", "#8db8ff", "#d64545", "#f3cfc8", "#cfe6d4", "#f5e6c8"];
const BG_MODELS = [["birefnet-matting", "BiRefNet Matting – chân dung, tóc đẹp (khuyên dùng)"], ["birefnet-hr-matting", "BiRefNet HR Matting 2048 – siêu nét, 2–3 phút"], ["birefnet-portrait", "BiRefNet Portrait – nhanh"], ["birefnet-general", "BiRefNet General – sản phẩm, vật thể"]];

/* ------------------------------------------------------------------ trạng thái */
const S = {
  defaults: {}, cfg: {}, images: [], cur: null, sel: new Set(), compare: "after", zoomMode: "fit",
  scale: 1, tx: 0, ty: 0, split: 50, rightTab: "portrait", userPresets: [], bgThumbs: {},
  brush: { mode: null, bgMode: null, size: 40 }, space: false, healPending: false,
  closed: (() => { try { return JSON.parse(localStorage.getItem("closedSections") || "{}"); } catch { return {}; } })(),
};
const cur = () => S.images.find((i) => i.id === S.cur);
const settings = () => cur()?.settings;

/* ------------------------------------------------------------------ API */
async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.method = o.method || "POST"; o.headers = { "Content-Type": "application/json" }; o.body = JSON.stringify(o.json); delete o.json; }
  const r = await fetch(path, o);
  if (r.status === 401) { showLogin(); throw new Error("Cần đăng nhập"); }
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r;
}
// Trang do máy chủ riêng phục vụ thì "tệp trên máy" là tệp của máy chủ: không dùng hộp thoại hệ điều hành
const hasNative = () => !S.cfg.remote && !!(window.pywebview && window.pywebview.api);
const errText = (e) => { const t = String(e.message || e).replace(/^\d{3} /, ""); try { return JSON.parse(t).detail || t; } catch { return t; } };
const TOUCH = matchMedia("(pointer: coarse)").matches;

function toast(msg, ms = 2400) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}
let busyTimer = null;
function busy(on, text = "Đang xử lý", delay = 220) {
  clearTimeout(busyTimer);
  if (on) busyTimer = setTimeout(() => { $("#busyText").textContent = text; $("#busy").hidden = false; }, delay);
  else $("#busy").hidden = true;
}

/* ------------------------------------------------------------------ nhập ảnh */
async function importDialog() {
  if (hasNative()) {
    const paths = await window.pywebview.api.open_files();
    if (paths && paths.length) await importPaths(paths);
  } else $("#fileInput").click();
}
async function importFiles(files) {
  files = [...files].filter((f) => f.size);
  if (!files.length) return;
  if (S.cfg.remote) {  // gửi từng ảnh lên máy chủ: thấy tiến độ, mạng chập chờn không mất cả loạt
    for (let i = 0; i < files.length; i++) {
      busy(true, `Đang gửi ảnh ${i + 1}/${files.length} lên máy chủ`, 0);
      if (files[i].size > S.cfg.max_upload - 1e4) { toast(`${files[i].name}: tệp quá lớn`, 4000); continue; }
      const fd = new FormData(); fd.append("files", files[i]);
      try {
        const list = await (await api("/api/import", { method: "POST", body: fd })).json();
        addImages(list); if (list[0]?.error) toast(list[0].error, 5000);
      } catch (e) { toast("Lỗi gửi ảnh: " + errText(e), 5000); break; }
    }
    return busy(false);
  }
  busy(true, `Đang nhập ${files.length} ảnh`);
  const fd = new FormData(); files.forEach((f) => fd.append("files", f));
  try { addImages(await (await api("/api/import", { method: "POST", body: fd })).json()); }
  catch (e) { toast("Lỗi nhập ảnh: " + e.message); }
  busy(false);
}
async function importPaths(paths) {
  busy(true, `Đang nhập ${paths.length} ảnh`);
  try { addImages(await (await api("/api/import_paths", { json: { paths } })).json()); }
  catch (e) { toast("Lỗi nhập ảnh: " + e.message); }
  busy(false);
}
function addImages(list) {
  const errs = list.filter((x) => x.error);
  const ok = list.filter((x) => !x.error);
  ok.forEach((x) => {
    const st = clone(S.defaults);
    S.images.push({ ...x, settings: st, hist: [{ label: "Ảnh gốc", s: clone(st) }], hi: 0, url: null, faces: null });
  });
  if (errs.length) toast(`Không mở được ${errs.length} tệp`);
  renderStrip();
  if (ok.length && (!S.cur || !cur())) select(ok[0].id);
  updateChrome();
}

/* ------------------------------------------------------------------ chọn ảnh */
function select(id) {
  S.cur = id;
  const im = cur();
  $("#fileName").textContent = im ? im.name : "Chưa có ảnh";
  const frame = $("#frame");
  const s = Math.min(1, 1600 / Math.max(im.w, im.h));
  im.pw = Math.round(im.w * s); im.ph = Math.round(im.h * s);
  frame.style.width = im.pw + "px"; frame.style.height = im.ph + "px";
  const pc = $("#paint"); pc.width = im.pw; pc.height = im.ph;
  $("#imgBefore").src = `/api/original/${id}`;
  $("#imgAfter").src = im.url || `/api/original/${id}`;
  $("#imgAfter").decode().then(computeHistogram).catch(() => {});
  updateChrome();  // hiện stage trước để đo kích thước khung
  setZoom("fit");
  renderStrip(); renderTools(); renderHistory();
  if (isEdited(im) && !im.url) scheduleRender(0);
  if (im.faces === null) api(`/api/analyze/${id}`).then((r) => r.json()).then((d) => { im.faces = d.faces; updateChrome(); }).catch(() => {});
}

function isEdited(im) {
  return Object.keys(S.defaults).some((k) => !["texture", "relight_preset", "relight_dir"].includes(k) && JSON.stringify(im.settings[k]) !== JSON.stringify(S.defaults[k]))
    || (im.settings.smooth > 0 && im.settings.texture !== S.defaults.texture);
}

function updateChrome() {
  const im = cur();
  $("#dropzone").hidden = !!im; $("#stage").hidden = !im;
  $("#undoBtn").disabled = !im || im.hi <= 0;
  $("#redoBtn").disabled = !im || im.hi >= im.hist.length - 1;
  $("#exportBtn").disabled = !im; $("#syncBtn").disabled = S.images.length < 2;
  $("#countLabel").textContent = S.sel.size > 1 ? `${S.sel.size}/${S.images.length} đã chọn` : `${S.images.length} ảnh`;
  const b = $("#faceBadge");
  if (im && im.faces !== null) { b.hidden = false; b.textContent = im.faces ? `${im.faces} khuôn mặt` : "Không thấy khuôn mặt"; b.classList.toggle("none", !im.faces); }
  else b.hidden = true;
}

/* ------------------------------------------------------------------ filmstrip */
function renderStrip() {
  const strip = $("#strip"); strip.innerHTML = "";
  S.images.forEach((im) => {
    const t = el("div", { className: "thumb" });
    t.classList.toggle("cur", im.id === S.cur);
    t.classList.toggle("sel", S.sel.has(im.id));
    t.classList.toggle("is-edited", isEdited(im));
    t.innerHTML = `<img src="${im.thumbUrl || `/api/thumb/${im.id}`}"><span class="edited">${ICON_CHECK}</span><button class="x" title="Gỡ khỏi danh sách">${ICON_X}</button><span class="nm"></span>`;
    t.querySelector(".nm").textContent = im.name;
    t.onclick = (e) => {
      if (e.metaKey || e.ctrlKey) { S.sel.has(im.id) ? S.sel.delete(im.id) : S.sel.add(im.id); renderStrip(); updateChrome(); return; }
      if (e.shiftKey && S.cur) {
        const a = S.images.findIndex((x) => x.id === S.cur), b = S.images.findIndex((x) => x.id === im.id);
        S.images.slice(Math.min(a, b), Math.max(a, b) + 1).forEach((x) => S.sel.add(x.id));
        renderStrip(); updateChrome(); return;
      }
      S.sel = new Set([im.id]); select(im.id);
    };
    t.querySelector(".x").onclick = (e) => { e.stopPropagation(); removeImage(im.id); };
    strip.appendChild(t);
  });
}
function removeImage(id) {
  const idx = S.images.findIndex((x) => x.id === id);
  if (idx < 0) return;
  api(`/api/images/${id}`, { method: "DELETE" }).catch(() => {});
  S.images.splice(idx, 1); S.sel.delete(id);
  if (S.cur === id) { S.cur = null; const n = S.images[Math.min(idx, S.images.length - 1)]; if (n) select(n.id); }
  renderStrip(); updateChrome();
}

/* ------------------------------------------------------------------ công cụ (panel phải) */
function fmt(k, v, min, max) {
  if (k === "exposure") return (v > 0 ? "+" : "") + Number(v).toFixed(2);
  if (k === "sharpen_radius") return Number(v).toFixed(1);
  if (max <= 1) return String(Math.round(v * 100));
  return (v > 0 ? "+" : "") + Math.round(v);
}
function trackPct(input) {
  const p = ((input.value - input.min) / (input.max - input.min)) * 100;
  input.style.setProperty("--p", p + "%");
}

function renderTools() {
  const body = $("#toolBody"); body.innerHTML = "";
  $$("#rightTabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === S.rightTab));
  const st = settings();
  if (!st) { body.innerHTML = '<p class="hint" style="padding-top:12px">Nhập ảnh để bắt đầu chỉnh sửa.</p>'; return; }
  syncBrush();
  const R = { background: renderBgTools, remove: renderRemoveTools, upscale: renderUpscaleTools,
    restore: renderRestoreTools, light: renderLightTools }[S.rightTab];
  if (R) { R(body, st); body.prepend(featStatusBox(S.rightTab)); return; }
  body.appendChild(featStatusBox(S.rightTab));

  if (S.rightTab === "color") { body.appendChild(histogramBox()); colorAiSections(body, st); }
  for (const sec of TOOLS[S.rightTab]) {
    const box = el("div", { className: "section" });
    box.classList.toggle("closed", !!S.closed[sec.id]);
    box.innerHTML = `<div class="sec-head">${ICON_CHEV}<h4>${sec.title}</h4><span class="dot"></span><button class="reset">Đặt lại</button></div><div class="sec-body"></div>`;
    const secBody = box.querySelector(".sec-body");
    const refreshDirty = () => box.classList.toggle("dirty", sec.keys.some(([k]) => !same(st[k], S.defaults[k])));
    if (sec.custom) CUSTOM[sec.custom](secBody, st, refreshDirty);
    else for (const [k, label, min = 0, max = 1, step = 0.01, kind] of sec.keys) {
      const c = el("div", { className: "ctl" });
      c.innerHTML = `<div class="ctl-top"><label></label><output></output></div><input type="range">`;
      c.querySelector("label").textContent = label;
      const inp = c.querySelector("input"), out = c.querySelector("output");
      Object.assign(inp, { min, max, step, value: st[k] });
      if (kind) inp.classList.add(kind); else if (min < 0) inp.classList.add("bipolar");
      const sync = () => { out.textContent = fmt(k, +inp.value, min, max); trackPct(inp); c.classList.toggle("changed", +inp.value !== S.defaults[k]); refreshDirty(); };
      sync();
      inp.oninput = () => { st[k] = +inp.value; sync(); scheduleRender(); };
      inp.onchange = () => commit(`${label} ${fmt(k, st[k], min, max)}`);
      inp.ondblclick = () => { st[k] = S.defaults[k]; inp.value = st[k]; sync(); scheduleRender(0); commit(`${label}: đặt lại`); };
      secBody.appendChild(c);
    }
    refreshDirty();
    box.querySelector(".sec-head").onclick = (e) => {
      if (e.target.closest(".reset")) return;
      box.classList.toggle("closed"); S.closed[sec.id] = box.classList.contains("closed");
      try { localStorage.setItem("closedSections", JSON.stringify(S.closed)); } catch {}
    };
    box.querySelector(".reset").onclick = () => {
      sec.keys.forEach(([k]) => (st[k] = clone(S.defaults[k])));
      commit(`Đặt lại ${sec.title.toLowerCase()}`); renderTools(); scheduleRender(0);
    };
    body.appendChild(box);
  }
}

function renderBgTools(body, st) {
  const sec = el("div", { className: "section" });
  sec.innerHTML = `<div class="sec-head"><h4>Chế độ nền</h4></div><div class="chips"></div>`;
  const chips = sec.querySelector(".chips");
  BG_MODES.forEach(([v, label, icon]) => {
    const b = el("button", { className: "chip" + (st.bg_mode === v ? " on" : "") }, icon + `<span>${label}</span>`);
    b.onclick = () => { st.bg_mode = v; commit(`Nền: ${label}`); renderTools(); scheduleRender(0); };
    chips.appendChild(b);
  });
  body.appendChild(sec);

  if (st.bg_mode === "color") {
    const s2 = el("div", { className: "section" });
    s2.innerHTML = `<div class="sec-head"><h4>Màu nền</h4></div><div class="swatches"></div>`;
    const sw = s2.querySelector(".swatches");
    SWATCHES.forEach((c) => {
      const b = el("button", { className: "swatch" + (st.bg_color.toLowerCase() === c ? " on" : ""), title: c });
      b.style.background = c; if (c === "#ffffff") b.style.boxShadow = "inset 0 0 0 1px #3a3f48";
      b.onclick = () => { st.bg_color = c; commit(`Màu nền ${c}`); renderTools(); scheduleRender(0); };
      sw.appendChild(b);
    });
    const pk = el("label", { className: "swatch picker" + (SWATCHES.includes(st.bg_color.toLowerCase()) ? "" : " on"), title: "Màu tuỳ chọn" });
    const ci = el("input", { type: "color", value: st.bg_color });
    ci.oninput = () => { st.bg_color = ci.value; scheduleRender(); };
    ci.onchange = () => { commit(`Màu nền ${ci.value}`); renderTools(); };
    pk.appendChild(ci); sw.appendChild(pk);
    body.appendChild(s2);
  }
  if (st.bg_mode === "blur") {
    const s2 = el("div", { className: "section" });
    s2.innerHTML = `<div class="sec-head"><h4>Xoá phông</h4></div><div class="ctl"><div class="ctl-top"><label>Độ mờ</label><output></output></div><input type="range" min="5" max="80" step="1"></div>`;
    const inp = s2.querySelector("input"), out = s2.querySelector("output");
    inp.value = st.bg_blur; out.textContent = st.bg_blur; trackPct(inp);
    inp.oninput = () => { st.bg_blur = +inp.value; out.textContent = inp.value; trackPct(inp); scheduleRender(); };
    inp.onchange = () => commit(`Độ mờ nền ${inp.value}`);
    body.appendChild(s2);
  }
  if (st.bg_mode === "image") {
    const s2 = el("div", { className: "section" });
    s2.innerHTML = `<div class="sec-head"><h4>Ảnh nền</h4></div><div class="bg-thumb">+ Chọn ảnh nền</div>`;
    const th = s2.querySelector(".bg-thumb");
    if (st.bg_image_id && S.bgThumbs[st.bg_image_id]) { th.style.backgroundImage = `url(${S.bgThumbs[st.bg_image_id]})`; th.textContent = ""; }
    th.onclick = () => $("#bgFileInput").click();
    body.appendChild(s2);
  }
  if (st.bg_mode !== "keep") {
    const sh = el("div", { className: "section" });
    sh.innerHTML = `<div class="sec-head"><h4>Sửa tóc bằng AI</h4></div><div class="hf"></div>
      <p class="hint">Làm gọn viền tóc bị lem/mờ và để AI vẽ bù tóc vào các lỗ hở giữa các lọn (chỗ nền lọt qua). 0 = giữ nguyên kết quả tách, 50 = khuyên dùng, 100 = viền gọn nhất.</p>`;
    sh.querySelector(".hf").appendChild(sliderRow("Mức sửa", Math.round((st.hair_fix ?? 0.5) * 100), 0, 100, 1,
      (v) => { st.hair_fix = v / 100; scheduleRender(250); }, (v) => commit(`Sửa tóc bằng AI ${v}`), null, Math.round(S.defaults.hair_fix * 100)));
    body.appendChild(sh);

    const sr = el("div", { className: "section" });
    const n = (st.strokes || []).filter((x) => x.m !== "heal").length;
    sr.innerHTML = `<div class="sec-head"><h4>Tinh chỉnh vùng chọn</h4></div>
      <div class="chips two">
        <button class="chip keep" data-m="keep"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 8v8M8 12h8"/></svg><span>Cọ giữ lại</span></button>
        <button class="chip erase" data-m="erase"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M8 12h8"/></svg><span>Cọ xoá nền</span></button>
      </div>
      <div class="brush-size"></div>
      <div class="stat"><span>Số nét</span><b>${n}</b></div>
      <div class="row-btns"><button class="btn" data-a="undo" ${n ? "" : "disabled"}>Bỏ nét cuối</button><button class="btn" data-a="clear" ${n ? "" : "disabled"}>Xoá các nét</button></div>
      <p class="hint">Tô <b>Giữ lại</b> lên phần tóc, tay, vai bị AI cắt mất; tô <b>Xoá nền</b> lên phần nền còn sót. Giữ <span class="kbd">Space</span> để kéo ảnh, <span class="kbd">[</span> <span class="kbd">]</span> đổi cỡ cọ.</p>`;
    sr.querySelectorAll(".chip").forEach((b) => {
      b.classList.toggle("on", S.brush.bgMode === b.dataset.m);
      b.onclick = () => { S.brush.bgMode = S.brush.bgMode === b.dataset.m ? null : b.dataset.m; renderTools(); };
    });
    sr.querySelector(".brush-size").appendChild(brushSizeCtl());
    sr.querySelector('[data-a="undo"]').onclick = () => removeStrokes((x) => x.m !== "heal", true, "Bỏ nét tinh chỉnh nền");
    sr.querySelector('[data-a="clear"]').onclick = () => removeStrokes((x) => x.m !== "heal", false, "Xoá nét tinh chỉnh nền");
    body.appendChild(sr);

    const s3 = el("div", { className: "section" });
    s3.innerHTML = `<div class="sec-head"><h4>Mô hình tách nền</h4></div><div class="field-row"><select></select></div><p class="hint">Lần đầu tách nền mỗi ảnh mất khoảng 20–30 giây (AI matting + tính lại từng sợi tóc + khử màu nền dính viền); sau đó chỉnh các thông số khác gần như tức thì. Bản HR 2048 cho viền nét nhất nhưng mất 2–3 phút mỗi ảnh.</p>`;
    const sel = s3.querySelector("select");
    BG_MODELS.filter(([v]) => (S.cfg.bg_models || {})[v] !== false).forEach(([v, l]) => sel.appendChild(el("option", { value: v, textContent: l + (v === "birefnet-hr-matting" && !modelsHave("hr") ? " (tải thêm 1,1GB)" : ""), selected: st.bg_model === v })));
    sel.onchange = async () => {
      if (sel.value === "birefnet-hr-matting" && !modelsHave("hr")) {
        sel.value = st.bg_model;
        if (!(await downloadModels("hr"))) return;
        sel.value = "birefnet-hr-matting";
      }
      st.bg_model = sel.value; commit("Đổi mô hình tách nền"); scheduleRender(0);
    };
    body.appendChild(s3);
  }
}


/* ------------------------------------------------------------------ chỉnh màu chuyên sâu */
function sliderRow(label, value, min, max, step, onInput, onChange, track, dflt = 0) {
  const c = el("div", { className: "ctl" });
  c.innerHTML = `<div class="ctl-top"><label></label><output></output></div><input type="range">`;
  c.querySelector("label").textContent = label;
  const inp = c.querySelector("input"), out = c.querySelector("output");
  Object.assign(inp, { min, max, step, value });
  if (track) inp.style.setProperty("--track", track); else if (min < 0) inp.classList.add("bipolar");
  const sync = () => { const v = +inp.value; out.textContent = (v > 0 && min < 0 ? "+" : "") + Math.round(v); trackPct(inp); c.classList.toggle("changed", v !== dflt); };
  sync();
  inp.oninput = () => { sync(); onInput(+inp.value); };
  inp.onchange = () => onChange(+inp.value);
  inp.ondblclick = () => { inp.value = dflt; sync(); onInput(dflt); onChange(dflt); };
  return c;
}
const hsv2css = (h, s = 1, v = 1) => {
  const f = (n) => { const k = (n + h / 60) % 6; return v - v * s * Math.max(0, Math.min(k, 4 - k, 1)); };
  return `rgb(${Math.round(f(5) * 255)},${Math.round(f(3) * 255)},${Math.round(f(1) * 255)})`;
};

// ---- Đường cong: nội suy cubic đơn điệu giống engine
function curveFn(pts) {
  const p = [...pts].sort((a, b) => a[0] - b[0]);
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]), n = p.length;
  const d = []; for (let i = 0; i < n - 1; i++) d.push((ys[i + 1] - ys[i]) / Math.max(1e-9, xs[i + 1] - xs[i]));
  const m = new Array(n).fill(0);
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] > 0 ? 2 / (1 / d[i - 1] + 1 / d[i]) : 0;
  m[0] = d[0]; m[n - 1] = d[n - 2];
  return (x) => {
    if (x <= xs[0]) return ys[0]; if (x >= xs[n - 1]) return ys[n - 1];
    let k = 0; while (k < n - 2 && x > xs[k + 1]) k++;
    const h = xs[k + 1] - xs[k], u = (x - xs[k]) / h;
    return (2 * u ** 3 - 3 * u ** 2 + 1) * ys[k] + (u ** 3 - 2 * u ** 2 + u) * h * m[k] + (-2 * u ** 3 + 3 * u ** 2) * ys[k + 1] + (u ** 3 - u ** 2) * h * m[k + 1];
  };
}
const CURVE_COLORS = { rgb: "#e8eaf0", r: "#ff5a5a", g: "#3fd27a", b: "#4d8bff" };
S.curveCh = "rgb";
function curveEditor(body, st, dirty) {
  const wrap = el("div", { className: "curve" });
  wrap.innerHTML = `<div class="seg full curve-ch">${["rgb", "r", "g", "b"].map((c) => `<button data-c="${c}"><i style="background:${CURVE_COLORS[c]}"></i>${c === "rgb" ? "RGB" : c.toUpperCase()}</button>`).join("")}</div>
    <canvas width="560" height="560"></canvas>
    <p class="hint">Bấm để thêm điểm, kéo để chỉnh, bấm đúp hoặc kéo ra ngoài để xoá điểm.</p>`;
  const cv = wrap.querySelector("canvas"), ctx = cv.getContext("2d"), N = 560;
  const pts = () => st.curve[S.curveCh];
  const draw = () => {
    ctx.clearRect(0, 0, N, N);
    ctx.fillStyle = "#121418"; ctx.fillRect(0, 0, N, N);
    const h = S.hist; // histogram nền
    if (h) {
      const arr = S.curveCh === "rgb" ? h.l : h[S.curveCh];
      const mx = Math.max(...arr.slice(2, 254)) || 1;
      ctx.fillStyle = "rgba(255,255,255,.07)"; ctx.beginPath(); ctx.moveTo(0, N);
      arr.forEach((v, i) => ctx.lineTo((i / 255) * N, N - Math.min(1, v / mx) * N * 0.9)); ctx.lineTo(N, N); ctx.fill();
    }
    ctx.strokeStyle = "rgba(255,255,255,.08)"; ctx.lineWidth = 2;
    for (let i = 1; i < 4; i++) { ctx.beginPath(); ctx.moveTo((i * N) / 4, 0); ctx.lineTo((i * N) / 4, N); ctx.moveTo(0, (i * N) / 4); ctx.lineTo(N, (i * N) / 4); ctx.stroke(); }
    ctx.strokeStyle = "rgba(255,255,255,.18)"; ctx.beginPath(); ctx.moveTo(0, N); ctx.lineTo(N, 0); ctx.stroke();
    ["r", "g", "b", "rgb"].forEach((c) => {
      if (c !== S.curveCh && same(st.curve[c], [[0, 0], [255, 255]])) return;
      const f = curveFn(st.curve[c]);
      ctx.strokeStyle = CURVE_COLORS[c]; ctx.globalAlpha = c === S.curveCh ? 1 : 0.35; ctx.lineWidth = c === S.curveCh ? 3 : 2;
      ctx.beginPath(); for (let x = 0; x <= 255; x++) { const y = Math.max(0, Math.min(255, f(x))); const px = (x / 255) * N, py = N - (y / 255) * N; x ? ctx.lineTo(px, py) : ctx.moveTo(px, py); } ctx.stroke();
    });
    ctx.globalAlpha = 1;
    pts().forEach(([x, y]) => { ctx.fillStyle = "#fff"; ctx.strokeStyle = "#000"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc((x / 255) * N, N - (y / 255) * N, 9, 0, 7); ctx.fill(); ctx.stroke(); });
    wrap.querySelectorAll(".curve-ch button").forEach((b) => b.classList.toggle("on", b.dataset.c === S.curveCh));
  };
  S.redrawCurve = draw;
  const pos = (e) => { const r = cv.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * 255, (1 - (e.clientY - r.top) / r.height) * 255, r]; };
  const set = (p) => { st.curve = { ...st.curve, [S.curveCh]: p }; draw(); dirty(); scheduleRender(); };
  let drag = -1;
  cv.onpointerdown = (e) => {
    const [x, y, r] = pos(e), p = pts().map((q) => [...q]);
    const tol = (14 / r.width) * 255;
    drag = p.findIndex(([px, py]) => Math.hypot(px - x, py - y) < tol);
    if (drag < 0) { p.push([Math.round(x), Math.round(curveFn(p)(x))]); p.sort((a, b) => a[0] - b[0]); drag = p.findIndex((q) => q[0] === Math.round(x)); }
    cv.setPointerCapture(e.pointerId); set(p);
  };
  cv.onpointermove = (e) => {
    if (drag < 0) return;
    const [x, y] = pos(e), p = pts().map((q) => [...q]);
    const lo = drag > 0 ? p[drag - 1][0] + 1 : 0, hi = drag < p.length - 1 ? p[drag + 1][0] - 1 : 255;
    const out = (y < -25 || y > 280) && drag > 0 && drag < p.length - 1;
    if (out) { p.splice(drag, 1); drag = -1; set(p); return; }
    p[drag] = [Math.round(Math.max(lo, Math.min(hi, x))), Math.round(Math.max(0, Math.min(255, y)))];
    set(p);
  };
  cv.onpointerup = () => { if (drag !== -2) commit("Đường cong " + S.curveCh.toUpperCase()); drag = -1; };
  cv.ondblclick = (e) => {
    const [x, y, r] = pos(e), p = pts().map((q) => [...q]); const tol = (14 / r.width) * 255;
    const i = p.findIndex(([px, py]) => Math.hypot(px - x, py - y) < tol);
    if (i > 0 && i < p.length - 1) { p.splice(i, 1); set(p); commit("Xoá điểm đường cong"); }
  };
  wrap.querySelectorAll(".curve-ch button").forEach((b) => (b.onclick = () => { S.curveCh = b.dataset.c; draw(); }));
  body.appendChild(wrap); draw();
}

// ---- HSL: 8 dải màu
S.hslMode = "hue";
function hslMixer(body, st, dirty) {
  const wrap = el("div");
  wrap.innerHTML = `<div class="seg full hsl-mode"><button data-m="hue">Màu sắc</button><button data-m="sat">Bão hoà</button><button data-m="lum">Độ sáng</button></div><div class="hsl-list"></div>`;
  const list = wrap.querySelector(".hsl-list");
  const draw = () => {
    list.innerHTML = "";
    wrap.querySelectorAll(".hsl-mode button").forEach((b) => b.classList.toggle("on", b.dataset.m === S.hslMode));
    BANDS.forEach(([b, label, hue]) => {
      const k = `${S.hslMode}_${b}`;
      const track = S.hslMode === "hue" ? `linear-gradient(to right, ${hsv2css((hue - 40 + 360) % 360)}, ${hsv2css(hue)}, ${hsv2css((hue + 40) % 360)})`
        : S.hslMode === "sat" ? `linear-gradient(to right, #808080, ${hsv2css(hue)})` : `linear-gradient(to right, #111, ${hsv2css(hue, 0.85, 0.75)}, #fff)`;
      const row = sliderRow(label, st[k], -100, 100, 1, (v) => { st[k] = v; dirty(); scheduleRender(); }, (v) => commit(`${label} (${{ hue: "màu", sat: "bão hoà", lum: "độ sáng" }[S.hslMode]}) ${v}`), track);
      row.querySelector("label").insertAdjacentHTML("afterbegin", `<i class="dotc" style="background:${hsv2css(hue)}"></i>`);
      list.appendChild(row);
    });
  };
  wrap.querySelectorAll(".hsl-mode button").forEach((b) => (b.onclick = () => { S.hslMode = b.dataset.m; draw(); }));
  draw(); body.appendChild(wrap);
}

// ---- Color Grading: bánh xe màu
function wheel(z, title, st, dirty, size) {
  const box = el("div", { className: "wheel" });
  box.innerHTML = `<div class="wl">${title}</div><div class="wc" style="width:${size}px;height:${size}px"><canvas width="${size * 2}" height="${size * 2}"></canvas><i></i></div>`;
  const cv = box.querySelector("canvas"), dot = box.querySelector("i"), N = size * 2, R = N / 2;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(N, N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dx = x - R, dy = y - R, d = Math.hypot(dx, dy) / R, o = (y * N + x) * 4;
    if (d > 1) { img.data[o + 3] = 0; continue; }
    const h = ((Math.atan2(-dy, dx) * 180) / Math.PI + 360) % 360, s = d * 0.85;
    const f = (n) => { const k = (n + h / 60) % 6; return 1 - s * Math.max(0, Math.min(k, 4 - k, 1)); };
    img.data[o] = f(5) * 205; img.data[o + 1] = f(3) * 205; img.data[o + 2] = f(1) * 205; img.data[o + 3] = d > 0.985 ? (1 - d) * 255 * 60 : 255;
  }
  ctx.putImageData(img, 0, 0);
  const place = () => {
    const h = (st[`cg_${z}_hue`] * Math.PI) / 180, s = st[`cg_${z}_sat`] / 100;
    dot.style.left = 50 + Math.cos(h) * s * 50 + "%"; dot.style.top = 50 - Math.sin(h) * s * 50 + "%";
    dot.style.background = s > 0.02 ? hsv2css(st[`cg_${z}_hue`], 0.9, 1) : "#fff";
  };
  const wc = box.querySelector(".wc");
  const setFrom = (e) => {
    const r = wc.getBoundingClientRect(), dx = e.clientX - r.left - r.width / 2, dy = e.clientY - r.top - r.height / 2;
    st[`cg_${z}_hue`] = Math.round(((Math.atan2(-dy, dx) * 180) / Math.PI + 360) % 360);
    st[`cg_${z}_sat`] = Math.round(Math.min(1, Math.hypot(dx, dy) / (r.width / 2)) * 100);
    place(); dirty(); scheduleRender();
  };
  let on = false;
  wc.onpointerdown = (e) => { on = true; wc.setPointerCapture(e.pointerId); setFrom(e); };
  wc.onpointermove = (e) => on && setFrom(e);
  wc.onpointerup = () => { on = false; commit(`Color grading: ${title.toLowerCase()}`); };
  wc.ondblclick = () => { st[`cg_${z}_hue`] = 0; st[`cg_${z}_sat`] = 0; place(); dirty(); scheduleRender(0); commit(`Đặt lại ${title.toLowerCase()}`); };
  place();
  const lum = sliderRow("Độ sáng", st[`cg_${z}_lum`], -100, 100, 1, (v) => { st[`cg_${z}_lum`] = v; dirty(); scheduleRender(); }, () => commit(`${title}: độ sáng`), "linear-gradient(to right,#111,#888,#fff)");
  box.appendChild(lum);
  return box;
}
function gradingPanel(body, st, dirty) {
  const row = el("div", { className: "wheels" });
  [["shadow", "Bóng tối"], ["mid", "Trung tính"], ["high", "Vùng sáng"]].forEach(([z, t]) => row.appendChild(wheel(z, t, st, dirty, 82)));
  body.appendChild(row);
  const g = el("div", { className: "wheels one" }); g.appendChild(wheel("global", "Toàn cục", st, dirty, 120)); body.appendChild(g);
  body.appendChild(sliderRow("Hoà trộn", st.cg_blend, 0, 100, 1, (v) => { st.cg_blend = v; dirty(); scheduleRender(); }, () => commit("Color grading: hoà trộn"), null, S.defaults.cg_blend));
  body.appendChild(sliderRow("Cân bằng", st.cg_balance, -100, 100, 1, (v) => { st.cg_balance = v; dirty(); scheduleRender(); }, () => commit("Color grading: cân bằng")));
}
const CUSTOM = { curve: curveEditor, hsl: hslMixer, grading: gradingPanel };

// ---- Histogram của ảnh đang hiển thị
function histogramBox() {
  const b = el("div", { className: "histo" }, `<canvas width="560" height="180"></canvas>`);
  S.histCanvas = b.querySelector("canvas"); drawHistogram(); return b;
}
function computeHistogram() {
  const img = $("#imgAfter"); if (!img.naturalWidth) return;
  const w = 256, h = Math.max(1, Math.round((256 * img.naturalHeight) / img.naturalWidth));
  const c = computeHistogram.c || (computeHistogram.c = document.createElement("canvas"));
  c.width = w; c.height = h; const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(img, 0, 0, w, h);
  const d = x.getImageData(0, 0, w, h).data, r = new Array(256).fill(0), g = r.slice(), bl = r.slice(), l = r.slice();
  for (let i = 0; i < d.length; i += 4) { if (d[i + 3] < 8) continue; r[d[i]]++; g[d[i + 1]]++; bl[d[i + 2]]++; l[Math.round(0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2])]++; }
  S.hist = { r, g, b: bl, l }; drawHistogram(); if (S.redrawCurve && document.contains($(".curve canvas"))) S.redrawCurve();
}
function drawHistogram() {
  const cv = S.histCanvas; if (!cv || !document.contains(cv)) return;
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H); ctx.fillStyle = "#121418"; ctx.fillRect(0, 0, W, H);
  if (!S.hist) return;
  const mx = Math.max(...["r", "g", "b"].flatMap((k) => S.hist[k].slice(2, 254))) || 1;
  ctx.globalCompositeOperation = "lighter";
  [["r", "rgba(255,70,70,.75)"], ["g", "rgba(60,210,110,.75)"], ["b", "rgba(70,130,255,.8)"]].forEach(([k, col]) => {
    ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(0, H);
    S.hist[k].forEach((v, i) => ctx.lineTo((i / 255) * W, H - Math.min(1, v / mx) * H * 0.95)); ctx.lineTo(W, H); ctx.fill();
  });
  ctx.globalCompositeOperation = "source-over";
}

function brushSizeCtl() {
  const c = el("div", { className: "ctl" });
  c.innerHTML = `<div class="ctl-top"><label>Cỡ cọ</label><output></output></div><input type="range" min="4" max="300" step="1">`;
  const inp = c.querySelector("input"), out = c.querySelector("output");
  inp.value = S.brush.size; out.textContent = S.brush.size + " px"; trackPct(inp);
  inp.oninput = () => { S.brush.size = +inp.value; out.textContent = inp.value + " px"; trackPct(inp); };
  return c;
}
function removeStrokes(pred, lastOnly, label) {
  const st = settings(); if (!st) return;
  const list = st.strokes || [];
  if (lastOnly) {
    let i = list.length - 1; while (i >= 0 && !pred(list[i])) i--;
    if (i < 0) return;
    st.strokes = list.filter((_, j) => j !== i);
  } else st.strokes = list.filter((x) => !pred(x));
  commit(label); renderTools(); scheduleRender(0);
}
/* ------------------------------------------------------------------ kiểm tra tính năng AI */
// Mỗi tab: tính năng nào cần mô hình -> kiểm tra chạy được chưa; lỗi thì có nút Tải lại (xoá tệp hỏng, tải lại, khởi động lại)
const TAB_FEATS = { background: ["background"], remove: ["remove"], upscale: ["upscale", "seedvr2"],
  restore: ["codeformer", "maxim"], light: ["relight"], color: ["color"] };
const FEAT_GROUP = { background: "core", remove: "core", upscale: "core", seedvr2: "seedvr2", codeformer: "codeformer",
  maxim: "maxim", color: "color", relight: "relight" };
S.checks = {};
function featStatusBox(tab) {
  const box = el("div", { className: "feat-status" });
  const feats = (TAB_FEATS[tab] || []).filter((f) => modelsHave(FEAT_GROUP[f]));
  if (!feats.length) { box.hidden = true; return box; }
  const draw = () => {
    box.innerHTML = "";
    for (const f of feats) {
      const c = S.checks[f], row = el("div", { className: "fs-row" });
      if (!c || c.pending) {
        row.classList.add("wait"); row.innerHTML = `<i></i><span>Đang kiểm tra ${c?.label || ""}…</span>`;
      } else if (c.ok) {
        row.classList.add("ok");
        row.innerHTML = `<i></i><span>${c.label}: sẵn sàng${c.cpu_fallback ? " (GPU lỗi, đang chạy bằng CPU)" : ""}</span>`;
      } else {
        row.classList.add("bad");
        row.innerHTML = `<i></i><span><b>${c.label}: chưa chạy được.</b> ${esc(c.error || "")}</span><div class="fs-btns"><button class="fs-fix">Tải lại</button><button class="fs-re">Kiểm tra lại</button></div>`;
        if (S.cfg.remote) { row.querySelector(".fs-btns").remove(); box.appendChild(row); continue; }
        row.querySelector(".fs-fix").onclick = () => repairFeature(f);
        row.querySelector(".fs-re").onclick = () => runCheck(f, true, draw);
      }
      box.appendChild(row);
    }
  };
  for (const f of feats) if (!S.checks[f]) runCheck(f, false, draw);
  draw();
  return box;
}
async function runCheck(f, force, draw) {
  S.checks[f] = { ...(S.checks[f] || {}), pending: true }; draw && draw();
  try { S.checks[f] = await (await api(`/api/check/${f}${force ? "?force=1" : ""}`)).json(); }
  catch (e) { S.checks[f] = { ok: false, error: e.message.slice(0, 300), label: f }; }
  if (TAB_FEATS[S.rightTab]?.includes(f)) { const b = $(".feat-status"); if (b) b.replaceWith(featStatusBox(S.rightTab)); }
}
async function repairFeature(f) {
  const g = FEAT_GROUP[f];
  toast("Đang kiểm tra tệp mô hình…", 4000);
  try { await api("/api/models/repair", { json: { groups: [g] } }); } catch {}
  for (const k in FEAT_GROUP) if (FEAT_GROUP[k] === g) delete S.checks[k];
  await refreshModels();
  await downloadModels(g);  // tải phần thiếu/hỏng; xong thì khởi động lại app
  renderTools();
}
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/* ------------------------------------------------------------------ tải mô hình AI */
const gb = (b) => b ? (b / 1e9 >= 1 ? (b / 1e9).toFixed(1).replace(".", ",") + "GB" : Math.round(b / 1e6) + "MB") : "";
async function refreshModels() { try { S.models = await (await api("/api/models")).json(); } catch {} return S.models; }
const modelsHave = (g) => !S.models || !!S.models.groups?.[g]?.installed;
function downloadModels(group) {
  if (S.cfg.remote) { toast("Máy chủ chưa tải mô hình này. Hãy nhờ người quản lý máy chủ tải.", 4500); return Promise.resolve(false); }
  // Promise<boolean>: true khi tải xong; nhóm "core" bắt buộc (không ẩn được)
  return new Promise(async (resolve) => {
    const info = S.models.groups[group], m = $("#dlModal"), req = group === "core";
    $("#dlTitle").textContent = req ? "Chuẩn bị lần đầu: tải mô hình AI" : `Tải thêm: ${info.label}`;
    $("#dlDesc").textContent = req
      ? `V-Creative cần tải ${gb(info.missing)} mô hình AI (chỉ một lần). Có thể đóng app giữa chừng, lần sau sẽ tải tiếp.`
      : `Cần tải ${gb(info.missing)} (chỉ một lần). Bạn vẫn dùng app bình thường trong lúc tải.`;
    $("#dlHide").hidden = req; $("#dlRetry").hidden = true; $("#dlStatus").textContent = "Đang kết nối…";
    $("#dlProgress i").style.width = "0"; $("#dlBytes").textContent = ""; $("#dlSpeed").textContent = "";
    m.hidden = false;
    let hidden = false;
    $("#dlHide").onclick = () => { hidden = true; m.hidden = true; resolve(false); };
    let tries = 0, retryTimer = null;
    const begin = async () => { $("#dlRetry").hidden = true; try { await api("/api/models/download", { json: { groups: [group] } }); } catch {} };
    $("#dlRetry").onclick = () => { clearTimeout(retryTimer); retryTimer = null; tries = 0; begin(); };
    await begin();
    const poll = async () => {
      const d = await refreshModels(), j = d.job;
      if (d.groups[group].installed) {
        m.hidden = true;
        if (await restartAfterDownload(req ? "mô hình AI" : info.label)) return;
        toast(req ? "Đã tải xong mô hình AI" : `Đã tải xong: ${info.label}`);
        S.cfg = await (await api("/api/config")).json(); const im = cur(); if (im) im.upInfo = null; renderTools();
        if (!hidden) resolve(true);
        return;
      }
      if (j.total) {
        $("#dlProgress i").style.width = (j.done / j.total) * 100 + "%";
        $("#dlBytes").textContent = `${gb(j.done) || "0MB"} / ${gb(j.total)}`;
        $("#dlSpeed").textContent = j.speed ? `${(j.speed / 1e6).toFixed(1)} MB/s · còn ${fmtSec((j.total - j.done) / j.speed)}` : "";
      }
      if (j.error && !j.running) {
        if (tries < 5 && !retryTimer) {  // tự tải lại (phần đã tải được giữ lại)
          tries++;
          $("#dlStatus").textContent = `Lỗi tải: ${j.error}. Tự thử lại sau 10 giây (lần ${tries}/5)…`;
          retryTimer = setTimeout(async () => { retryTimer = null; await begin(); }, 10000);
        } else if (!retryTimer) {
          $("#dlStatus").textContent = "Lỗi tải: " + j.error + ". Kiểm tra mạng rồi bấm Thử lại (phần đã tải được giữ lại).";
        }
        $("#dlRetry").hidden = false;
      } else if (j.running) $("#dlStatus").textContent = "Đang tải " + (j.file || "");
      setTimeout(poll, 700);
    };
    poll();
  });
}

// Tải xong mô hình -> khởi động lại app để nạp mô hình mới (hỏi trước nếu đang có ảnh mở)
async function restartAfterDownload(label) {
  if (!hasNative()) return false;  // chạy trên trình duyệt (phát triển): không khởi động lại
  if (S.images && S.images.length && !confirm(`Đã tải xong ${label}. Khởi động lại V-Creative để dùng ngay?\n(Ảnh đang mở sẽ phải mở lại; chọn Huỷ để tiếp tục làm việc.)`)) return false;
  toast(`Đã tải xong ${label}. Đang khởi động lại…`, 10000);
  try { const r = await (await api("/api/restart", { json: {} })).json(); return !!r.ok; } catch { return false; }
}

/* ------------------------------------------------------------------ Upscale AI */
const UP_SCALES = [[0, "Tắt"], [2, "2×"], [4, "4×"]];
const UP_MODES = [["auto", "Tự động"], ["clean", "Ảnh sạch"], ["real", "Ảnh nén, nhiễu"]];
const fmtSec = (s) => (s < 60 ? `~${Math.max(5, Math.round(s / 5) * 5)} giây` : `~${Math.round(s / 60)} phút`);
function renderUpscaleTools(body, st) {
  const im = cur();
  if (!im.upInfo) {
    body.innerHTML = '<p class="hint" style="padding-top:12px">Đang phân tích chất lượng ảnh…</p>';
    api(`/api/upscale_info/${im.id}`).then((r) => r.json()).then((d) => { im.upInfo = d; if (cur() === im && S.rightTab === "upscale") renderTools(); }).catch(() => {});
    return;
  }
  const info = im.upInfo;
  const sec = el("div", { className: "section" });
  sec.innerHTML = `<div class="sec-head"><h4>Upscale AI</h4></div><div class="seg full up-scale"></div><div class="up-stats"></div>`;
  const seg = sec.querySelector(".up-scale");
  UP_SCALES.forEach(([v, label]) => {
    const b = el("button", { className: (+st.upscale || 0) === v ? "on" : "" }); b.textContent = label;
    b.onclick = () => { st.upscale = v; commit(v ? `Upscale AI ${label}` : "Tắt upscale"); renderTools(); };
    seg.appendChild(b);
  });
  const sc = +st.upscale || 0;
  const diff = info.diffusion && (st.up_engine || "diffusion") === "diffusion";
  const eff = sc ? Math.min(sc, diff ? (sc === 4 ? info.dmax4 : info.dmax2) : (sc === 4 ? info.max4 : info.max2)) : 1;
  const secs = diff ? (sc === 4 ? info.dsec4 : info.dsec2) : info.sec2;
  const ow = Math.round(im.w * eff), oh = Math.round(im.h * eff);
  sec.querySelector(".up-stats").innerHTML = `
    <div class="stat"><span>Ảnh gốc</span><b>${im.w} × ${im.h}</b></div>
    <div class="stat"><span>Khi xuất</span><b>${sc ? `${ow} × ${oh}` : "giữ nguyên"}</b></div>
    ${sc ? `<div class="stat sub"><span>Thời gian xử lý</span><b>${fmtSec(secs)}</b></div>` : ""}
    ${sc && eff < sc - 0.01 ? `<p class="hint">Ảnh quá lớn: giới hạn ở ${eff.toFixed(2)}× để không tràn bộ nhớ.</p>` : ""}`;
  body.appendChild(sec);

  if (info.diffusion || info.gpu) {
    const se = el("div", { className: "section" });
    se.innerHTML = `<div class="sec-head"><h4>Công nghệ</h4></div><div class="up-engines"></div>`;
    [["diffusion", "Tạo chi tiết AI", "SeedVR2 (diffusion). Dựng lại sợi tóc, lỗ chân lông, mi mắt, vải như ảnh chụp độ phân giải cao. Chất lượng cao nhất, chậm."],
     ["fast", "Nhanh", "DAT2. Làm nét và khử nén JPG nhanh, nhưng không tạo thêm chi tiết mới."]].forEach(([v, t, d]) => {
      const noGpu = v === "diffusion" && info.gpu && info.gpu.backend === "cpu";
      const needDl = v === "diffusion" && !noGpu && !info.diffusion_installed;
      const b = el("button", { className: "opt" + (diff === (v === "diffusion") ? " on" : "") + (noGpu ? " disabled" : "") });
      b.innerHTML = `<b></b><span></span>`; b.querySelector("b").textContent = t; b.querySelector("span").textContent = d;
      if (noGpu) b.querySelector("span").textContent = "Cần card đồ hoạ NVIDIA (khuyên dùng từ 8GB VRAM). Máy này không có nên chỉ dùng được chế độ Nhanh.";
      if (needDl) { const x = el("span", { className: "btn dl" }); x.textContent = `Tải thêm ${gb(S.models?.groups?.seedvr2?.missing)} để dùng`; b.appendChild(x); }
      b.onclick = async () => {
        if (noGpu) return;
        if (needDl) { if (!(await downloadModels("seedvr2"))) return; im.upInfo = null; }
        st.up_engine = v; commit(`Upscale: ${t}`); renderTools();
      };
      se.querySelector(".up-engines").appendChild(b);
    });
    body.appendChild(se);
  }

  const s4 = el("div", { className: "section" });
  s4.innerHTML = `<button class="btn primary full" id="upTry">Xem thử vùng đang xem</button>
    <p class="hint">Upscale chạy khi bấm <b>Xuất ảnh</b> (ở độ phân giải đầy đủ).${diff ? " Xem thử mất khoảng 30–60 giây (nạp mô hình)." : ""}</p>`;
  s4.querySelector("#upTry").onclick = upPreview;
  if (diff) return body.appendChild(s4);

  const s2 = el("div", { className: "section" });
  const det = info.model === "clean" ? "ảnh sạch" : "ảnh nén/nhiễu";
  s2.innerHTML = `<div class="sec-head"><h4>Loại ảnh</h4></div><div class="seg full up-mode"></div>
    <p class="hint">Tự động: phát hiện đây là <b>${det}</b>. “Ảnh sạch” cho chi tiết sắc nhất với ảnh máy ảnh/PNG; “Ảnh nén, nhiễu” cho ảnh mạng, điện thoại, ảnh cũ (khử khối JPG, nhiễu).</p>`;
  const sm = s2.querySelector(".up-mode");
  UP_MODES.forEach(([v, label]) => {
    const b = el("button", { className: (st.up_mode || "auto") === v ? "on" : "" }); b.textContent = label;
    b.onclick = () => { st.up_mode = v; commit(`Loại ảnh: ${label}`); renderTools(); };
    sm.appendChild(b);
  });
  body.appendChild(s2);

  const s3 = el("div", { className: "section" });
  s3.innerHTML = `<div class="sec-head"><h4>Phục hồi khuôn mặt</h4></div><div class="uf"></div>
    <p class="hint">AI vẽ lại mắt, mi, môi cho rõ nét khi khuôn mặt trong ảnh nhỏ hoặc mờ, giữ nguyên đường nét và màu da. 0 = tắt.</p>`;
  s3.querySelector(".uf").appendChild(sliderRow("Mức phục hồi", Math.round((st.up_face ?? 0.7) * 100), 0, 100, 1,
    (v) => { st.up_face = v / 100; }, (v) => commit(`Phục hồi khuôn mặt ${v}`), null, Math.round(S.defaults.up_face * 100)));
  body.appendChild(s3);
  body.appendChild(s4);
}
async function upPreview() {
  const im = cur(), st = settings(); if (!im) return;
  const stage = $("#stage").getBoundingClientRect();
  const x = Math.min(1, Math.max(0, (stage.width / 2 - S.tx) / S.scale / im.pw));
  const y = Math.min(1, Math.max(0, (stage.height / 2 - S.ty) / S.scale / im.ph));
  const m = $("#upModal"), box = $("#upCmp");
  m.hidden = false; box.classList.add("loading"); $("#upInfo").textContent = "Đang upscale vùng ở giữa khung nhìn…";
  $("#upBefore").removeAttribute("src"); $("#upAfter").removeAttribute("src");
  m.querySelector("[data-close]").onclick = () => (m.hidden = true);
  try {
    const d = await (await api("/api/upscale_preview", { json: { id: im.id, settings: { ...st, upscale: +st.upscale || 4 }, x, y } })).json();
    $("#upBefore").src = d.before; $("#upAfter").src = d.after;
    await Promise.all([$("#upBefore").decode(), $("#upAfter").decode()]).catch(() => {});
    $("#upInfo").textContent = `Vùng ${d.src} px → ${d.size} px · ${d.model === "diffusion" ? "SeedVR2 tạo chi tiết" : d.model === "clean" ? "DAT2 ảnh sạch" : "DAT2 ảnh nén/nhiễu"} · ${(d.ms / 1000).toFixed(1)} giây. Kéo trên ảnh để so sánh.`
      + (im.w > 1600 || im.h > 1600 ? " (Ảnh lớn: xem thử trên ảnh gốc chưa chỉnh.)" : "");
  } catch (e) { $("#upInfo").textContent = "Lỗi: " + errText(e); }
  box.classList.remove("loading");
  const setP = (p) => { $("#upAfterWrap").style.clipPath = `inset(0 0 0 ${p}%)`; $("#upLine").style.left = p + "%"; };
  setP(50);
  const move = (e) => { const r = box.getBoundingClientRect(); setP(Math.min(100, Math.max(0, ((e.clientX - r.left) / r.width) * 100))); };
  box.onpointerdown = (e) => { box.setPointerCapture(e.pointerId); move(e); box.onpointermove = move; };
  box.onpointerup = () => (box.onpointermove = null);
}

/* ------------------------------------------------------------------ Tính năng AI: phục hồi, màu AI, ánh sáng */
async function ensureAi(force) {
  if (!S.ai || force) { try { S.ai = await (await api("/api/ai_info")).json(); } catch { S.ai = null; } }
  return S.ai;
}
function aiPending(body) {
  if (S.ai) return false;
  body.innerHTML = '<p class="hint" style="padding-top:12px">Đang kiểm tra mô hình AI…</p>';
  ensureAi().then(() => renderTools());
  return true;
}
function dlButton(group, text) {
  const b = el("button", { className: "btn full" });
  const miss = S.models?.groups?.[group]?.missing;
  b.textContent = `${text}${miss ? ` (tải ${gb(miss)})` : ""}`;
  b.onclick = async () => { if (await downloadModels(group)) { await ensureAi(true); renderTools(); } };
  return b;
}
function section(title, hint) {
  const s = el("div", { className: "section" });
  s.innerHTML = `<div class="sec-head"><h4></h4></div><div class="sb"></div>${hint ? '<p class="hint"></p>' : ""}`;
  s.querySelector("h4").textContent = title;
  if (hint) s.querySelector(".hint").innerHTML = hint;
  return [s, s.querySelector(".sb")];
}
const pct = (v) => Math.round((v ?? 0) * 100);

function renderRestoreTools(body, st) {
  if (aiPending(body)) return;
  const ai = S.ai;
  // --- CodeFormer
  const [s1, b1] = section("Phục hồi khuôn mặt (CodeFormer)",
    "AI vẽ lại mắt, mi, môi, da cho khuôn mặt mờ, vỡ, ảnh cũ hay ảnh chụp điện thoại. <b>Giống người thật</b> cao thì giữ đúng đường nét; thấp thì nét và đẹp hơn nhưng có thể hơi khác. Lần đầu mỗi ảnh mất vài giây.");
  if (ai.codeformer_off) b1.insertAdjacentHTML("beforeend", '<p class="hint">Người quản lý máy chủ chưa bật CodeFormer cho thành viên (giấy phép chỉ cho dùng phi thương mại).</p>');
  else if (!ai.codeformer) b1.appendChild(dlButton("codeformer", "Tải CodeFormer"));
  else {
    b1.appendChild(sliderRow("Mức phục hồi", pct(st.cf_amount), 0, 100, 1, (v) => { st.cf_amount = v / 100; scheduleRender(200); }, (v) => commit(`CodeFormer ${v}`)));
    b1.appendChild(sliderRow("Giống người thật", pct(st.cf_fidelity ?? 0.6), 0, 100, 1, (v) => { st.cf_fidelity = v / 100; }, (v) => { commit(`Độ giống người thật ${v}`); scheduleRender(0); }, null, 60));
    if (S.cur && cur().faces === 0) b1.insertAdjacentHTML("beforeend", '<p class="hint">Không tìm thấy khuôn mặt trong ảnh này.</p>');
  }
  body.appendChild(s1);
  // --- MAXIM
  const [s2, b2] = section("Phục hồi ảnh (MAXIM)",
    "Bật một hoặc nhiều mục, áp theo thứ tự từ trên xuống, trước mọi chỉnh sửa khác. Xem trước mất khoảng 10–20 giây mỗi mục; khi xuất ảnh lớn mất 1–3 phút mỗi mục. <b>Khử mờ</b> chỉ sửa mờ do rung tay/chuyển động, không sửa ảnh lệch nét." + (S.ai?.gpu?.backend === "cpu" ? " <b>Máy không có GPU: chạy rất chậm.</b>" : ""));
  const ORDER = ["denoise", "deblur", "dehaze", "enhance", "lowlight", "derain", "raindrop"];
  const EXP = new Set(["lowlight", "derain", "raindrop", "dehaze"]);
  const tasks = Object.entries(ai.maxim || {}).sort((a, b) => ORDER.indexOf(a[0]) - ORDER.indexOf(b[0]));
  if (!tasks.some(([, t]) => t.ok)) b2.appendChild(dlButton("maxim", "Tải mô hình MAXIM"));
  else {
    const box = el("div", { className: "up-engines" });
    const on = new Set(st.mx_tasks || []);
    tasks.filter(([, t]) => t.ok).forEach(([k, t]) => {
      const b = el("button", { className: "opt" + (on.has(k) ? " on" : "") });
      b.innerHTML = "<b></b>"; b.querySelector("b").textContent = (on.has(k) ? "✓ " : "") + t.label + (EXP.has(k) ? " · thử nghiệm" : "");
      b.onclick = () => {
        on.has(k) ? on.delete(k) : on.add(k);
        st.mx_tasks = tasks.map(([x]) => x).filter((x) => on.has(x));
        commit(`${on.has(k) ? "Bật" : "Tắt"} ${t.label}`); renderTools(); scheduleRender(0);
      };
      box.appendChild(b);
    });
    b2.appendChild(box);
  }
  body.appendChild(s2);
}

function colorAiSections(body, st) {
  if (!S.ai) { ensureAi().then(() => S.rightTab === "color" && renderTools()); return; }
  const ai = S.ai;
  const [s1, b1] = section("Màu tự động AI",
    "AI (PPR10K, học từ ảnh chân dung do thợ chuyên nghiệp chỉnh) tự cân màu da, sáng tối và tông ảnh. Kéo thanh để chọn mức; các chỉnh tay bên dưới áp tiếp lên kết quả.");
  if (!ai.auto) b1.appendChild(dlButton("color", "Tải mô hình màu tự động"));
  else {
    const ex = Object.entries(ai.experts || {});
    if (ex.length > 1) {
      const seg = el("div", { className: "seg full" });
      ex.forEach(([k, label]) => {
        const b = el("button", { className: (st.auto_expert || "a") === k ? "on" : "", title: label }); b.textContent = label.split(/ [–(]|,/)[0];
        b.onclick = () => { st.auto_expert = k; if (!st.auto_color) st.auto_color = 0.65; commit(`Màu tự động: ${label}`); renderTools(); scheduleRender(0); };
        seg.appendChild(b);
      });
      b1.appendChild(seg);
    }
    b1.appendChild(sliderRow("Mức áp dụng", pct(st.auto_color), 0, 100, 1, (v) => { st.auto_color = v / 100; scheduleRender(); }, (v) => commit(`Màu tự động ${v}`)));
  }
  body.appendChild(s1);

  const [s2, b2] = section("Lấy màu từ ảnh mẫu",
    "Chọn một ảnh có tông màu bạn thích (ảnh của thợ khác, khung hình phim…). App chép tông màu đó sang ảnh đang sửa. Bật <b>Giữ sáng tối gốc</b> để chỉ lấy màu, không đổi độ sáng.");
  const th = el("div", { className: "bg-thumb" }); th.textContent = "+ Chọn ảnh mẫu";
  if (st.ref_id && S.refThumbs?.[st.ref_id]) { th.style.backgroundImage = `url(${S.refThumbs[st.ref_id]})`; th.textContent = ""; }
  th.onclick = () => $("#refFileInput").click();
  b2.appendChild(th);
  if (st.ref_id) {
    const sel = el("select");
    Object.entries(ai.methods || {}).forEach(([k, l]) => sel.appendChild(el("option", { value: k, textContent: l, selected: (st.ref_method || "portrait") === k })));
    sel.onchange = () => { st.ref_method = sel.value; commit("Đổi cách lấy màu"); scheduleRender(0); };
    const fr = el("div", { className: "field-row" }); fr.appendChild(sel); b2.appendChild(fr);
    b2.appendChild(sliderRow("Mức áp dụng", pct(st.ref_amount ?? 0.8), 0, 100, 1, (v) => { st.ref_amount = v / 100; scheduleRender(); }, (v) => commit(`Màu ảnh mẫu ${v}`), null, 80));
    b2.appendChild(sliderRow("Bảo vệ màu da", pct(st.ref_skin ?? 0.5), 0, 100, 1, (v) => { st.ref_skin = v / 100; scheduleRender(); }, (v) => commit(`Bảo vệ màu da ${v}`), null, 50));
    const lab = el("label", { className: "check" });
    lab.innerHTML = `<input type="checkbox" ${st.ref_keep_luma ? "checked" : ""}> Giữ sáng tối gốc`;
    lab.querySelector("input").onchange = (e) => { st.ref_keep_luma = e.target.checked; commit("Giữ sáng tối gốc"); scheduleRender(0); };
    b2.appendChild(lab);
    const rm = el("button", { className: "btn full" }); rm.textContent = "Bỏ ảnh mẫu";
    rm.onclick = () => { st.ref_id = ""; commit("Bỏ ảnh mẫu"); renderTools(); scheduleRender(0); };
    b2.appendChild(rm);
  }
  body.appendChild(s2);
}
async function uploadRef(file) {
  const fd = new FormData(); fd.append("file", file);
  busy(true, "Đang nạp ảnh mẫu…", 0);
  try {
    const d = await (await api("/api/ref_image", { method: "POST", body: fd })).json();
    (S.refThumbs = S.refThumbs || {})[d.id] = d.thumb;
    const st = settings(); st.ref_id = d.id; if (!st.ref_amount) st.ref_amount = 0.8;
    commit("Lấy màu từ ảnh mẫu"); renderTools(); scheduleRender(0);
  } catch (e) { toast("Không nạp được ảnh mẫu: " + e.message); }
  busy(false);
}

function renderLightTools(body, st) {
  if (aiPending(body)) return;
  const ai = S.ai, im = cur();
  const [s0, b0] = section("Ánh sáng AI (IC-Light)",
    "AI dựng lại ánh sáng chiếu lên người theo bối cảnh và hướng bạn chọn, giữ nguyên khuôn mặt và chi tiết. Sau khi tạo, kéo <b>Mức áp dụng</b> để điều chỉnh tức thì.");
  if (!ai.relight) { b0.appendChild(dlButton("relight", "Tải mô hình IC-Light")); body.appendChild(s0); return; }
  if (!ai.relight_usable) {
    b0.insertAdjacentHTML("beforeend", '<p class="hint">Máy không có card đồ hoạ NVIDIA / Apple: chạy bằng CPU sẽ rất chậm (nhiều phút mỗi lần).</p>');
  }
  body.appendChild(s0);
  const [s1, b1] = section("Bối cảnh ánh sáng");
  const chips = el("div", { className: "chips two" });
  const pset = st.relight_preset || Object.keys(ai.relight_presets)[0];
  Object.entries(ai.relight_presets).forEach(([k, label]) => {
    const b = el("button", { className: "chip" + (pset === k ? " on" : "") }); b.innerHTML = "<span></span>"; b.querySelector("span").textContent = label;
    b.onclick = () => { st.relight_preset = k; renderTools(); };
    chips.appendChild(b);
  });
  b1.appendChild(chips);
  body.appendChild(s1);
  const [s2, b2] = section("Hướng sáng");
  const seg = el("div", { className: "seg full" });
  Object.entries(ai.relight_dirs).forEach(([k, label]) => {
    const b = el("button", { className: (st.relight_dir || "left") === k ? "on" : "" }); b.textContent = label;
    b.onclick = () => { st.relight_dir = k; renderTools(); };
    seg.appendChild(b);
  });
  b2.appendChild(seg);
  const go = el("button", { className: "btn primary full" }); go.textContent = "Tạo ánh sáng";
  const prog = el("div", { className: "progress", hidden: true }); prog.innerHTML = "<i></i>";
  const msg = el("p", { className: "hint" }); msg.textContent = `Mỗi lần tạo mất khoảng ${fmtSec(ai.relight_sec || 60)} (lần đầu lâu hơn do nạp mô hình). Bấm lại để có biến thể khác.`;
  go.onclick = async () => {
    const seed = st.relight_key && st.relight_key.startsWith(`${pset}|${st.relight_dir || "left"}|`) ? Math.floor(Math.random() * 1e6) : 12345;
    go.disabled = true; prog.hidden = false; msg.textContent = "Đang tách chủ thể…";
    try {
      const { job } = await (await api("/api/relight", { json: { id: im.id, preset: pset, direction: st.relight_dir || "left", seed } })).json();
      for (;;) {
        const j = await (await api(`/api/job/${job}`)).json();
        prog.querySelector("i").style.width = (j.pct || 0) * 100 + "%";
        if (j.stage === "queue" && j.ahead) msg.textContent = `Đang chờ máy chủ: còn ${j.ahead} việc phía trước…`;
        if (j.stage === "alpha") msg.textContent = "Đang tách chủ thể…";
        if (j.stage === "relight") msg.textContent = `AI đang dựng ánh sáng… ${Math.round((j.pct || 0) * 100)}%`;
        if (j.finished) {
          if (j.errors.length) throw new Error(j.errors[0]);
          st.relight_key = j.key; st.relight_preset = pset; if (!st.relight_amount) st.relight_amount = 1;
          commit(`Ánh sáng: ${ai.relight_presets[pset]}`); break;
        }
        await new Promise((r) => setTimeout(r, 600));
      }
    } catch (e) { toast("Lỗi tạo ánh sáng: " + e.message.slice(0, 160)); }
    if (cur() === im && S.rightTab === "light") renderTools();
    scheduleRender(0);
  };
  b2.appendChild(go); b2.appendChild(prog); b2.appendChild(msg);
  body.appendChild(s2);
  if (st.relight_key) {
    const [s3, b3] = section("Kết quả");
    b3.appendChild(sliderRow("Mức áp dụng", pct(st.relight_amount ?? 1), 0, 150, 1, (v) => { st.relight_amount = v / 100; scheduleRender(); }, (v) => commit(`Ánh sáng ${v}`), null, 100));
    b3.appendChild(sliderRow("Ánh sáng lên nền", pct(st.relight_bg), 0, 100, 1, (v) => { st.relight_bg = v / 100; scheduleRender(); }, (v) => commit(`Ánh sáng lên nền ${v}`)));
    const rm = el("button", { className: "btn full" }); rm.textContent = "Bỏ ánh sáng AI";
    rm.onclick = () => { st.relight_key = ""; commit("Bỏ ánh sáng AI"); renderTools(); scheduleRender(0); };
    b3.appendChild(rm);
    body.appendChild(s3);
  }
}

function renderRemoveTools(body, st) {
  const n = (st.strokes || []).filter((x) => x.m === "heal").length;
  const sec = el("div", { className: "section" });
  sec.innerHTML = `<div class="sec-head"><h4>Xoá vật thể</h4></div>
    <p class="hint">Tô lên thứ cần xoá: mụn, nốt ruồi, sợi tóc con, vết bẩn, dây điện, người thừa… Thả chuột là AI tự lấp lại theo vùng xung quanh.</p>
    <div class="brush-size"></div>
    <div class="stat"><span>Số vùng đã xoá</span><b>${n}</b></div>
    <div class="row-btns"><button class="btn" data-a="undo" ${n ? "" : "disabled"}>Bỏ nét cuối</button><button class="btn" data-a="clear" ${n ? "" : "disabled"}>Xoá tất cả</button></div>
    <p class="hint">Mẹo: tô phủ kín vật cần xoá và lấn ra ngoài một chút. Nốt nhỏ được vá tức thì; vùng lớn dùng AI LaMa, mất khoảng 3 giây.<br>
    <span class="kbd">[</span> <span class="kbd">]</span> đổi cỡ cọ · giữ <span class="kbd">Space</span> để kéo ảnh · <span class="kbd">⌘</span> + cuộn để zoom.</p>`;
  sec.querySelector(".brush-size").appendChild(brushSizeCtl());
  sec.querySelector('[data-a="undo"]').onclick = () => removeStrokes((x) => x.m === "heal", true, "Bỏ vùng xoá cuối");
  sec.querySelector('[data-a="clear"]').onclick = () => removeStrokes((x) => x.m === "heal", false, "Bỏ tất cả vùng xoá");
  body.appendChild(sec);
}
function syncBrush() {
  const st = settings();
  let m = null;
  if (st && S.rightTab === "remove") m = "heal";
  else if (st && S.rightTab === "background" && st.bg_mode !== "keep") m = S.brush.bgMode;
  S.brush.mode = m;
  $("#stage").classList.toggle("brush", !!m);
  const c = $("#brushCursor"); c.className = "brush-cursor" + (m ? " " + m : ""); if (!m) c.hidden = true;
  if (m && S.compare !== "after") setCompare("after");
}
const BRUSH_COLORS = { heal: "rgba(255,64,96,1)", keep: "rgba(47,221,139,1)", erase: "rgba(255,90,90,1)" };
function clearPaint() {
  const c = $("#paint"); c.getContext("2d").clearRect(0, 0, c.width, c.height);
}

/* ------------------------------------------------------------------ lịch sử */
function commit(label) {
  const im = cur(); if (!im) return;
  im.hist = im.hist.slice(0, im.hi + 1);
  im.hist.push({ label, s: clone(im.settings) });
  if (im.hist.length > 200) im.hist.shift();
  im.hi = im.hist.length - 1;
  renderHistory(); updateChrome(); markEdited(im);
}
function markEdited(im) {
  const t = $$("#strip .thumb")[S.images.indexOf(im)];
  if (t) t.classList.toggle("is-edited", isEdited(im));
}
function goHistory(i) {
  const im = cur(); if (!im || i < 0 || i >= im.hist.length) return;
  im.hi = i; im.settings = clone(im.hist[i].s);
  renderTools(); renderHistory(); updateChrome(); markEdited(im); scheduleRender(0);
}
function renderHistory() {
  const box = $("#historyList"); box.innerHTML = "";
  const im = cur(); if (!im) return;
  im.hist.forEach((h, i) => {
    const b = el("button", { className: i === im.hi ? "on" : i > im.hi ? "future" : "" }, "<i></i><span></span>");
    b.querySelector("span").textContent = h.label;
    b.onclick = () => goHistory(i);
    box.prepend(b);
  });
}

/* ------------------------------------------------------------------ render */
let renderTimer = null, renderCtl = null, renderSeq = 0;
function scheduleRender(delay = 70) {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(doRender, delay);
}
async function doRender() {
  const im = cur(); if (!im) return;
  if (renderCtl) renderCtl.abort();
  renderCtl = new AbortController();
  const seq = ++renderSeq;
  const st = clone(im.settings);
  const firstBg = st.bg_mode !== "keep" && !(im.bgDone || {})[st.bg_model];
  // việc nhẹ (kéo slider) không hiện chỉ báo, tránh nháy; chỉ hiện khi xử lý lâu
  const rk = JSON.stringify([st.mx_tasks, st.cf_amount > 0 && st.cf_fidelity, st.auto_color > 0 && st.auto_expert, st.ref_id, st.ref_method]);
  im.aiKeys = im.aiKeys || new Set();
  const aiNew = rk !== JSON.stringify([(st.mx_tasks || []).length ? null : st.mx_tasks, false, false, st.ref_id || "", st.ref_method]) && !im.aiKeys.has(rk);
  const heavy = firstBg || S.healPending || aiNew;
  busy(true, firstBg ? "Đang tách nền bằng AI…" : S.healPending ? "AI đang xoá…" : aiNew ? "AI đang xử lý ảnh…" : "Đang xử lý", heavy ? 150 : 900);
  try {
    const r = await api("/api/render", { json: { id: im.id, settings: st }, signal: renderCtl.signal });
    const blob = await r.blob();
    if (seq !== renderSeq) return;
    if (st.bg_mode !== "keep") (im.bgDone = im.bgDone || {})[st.bg_model] = true;
    im.aiKeys.add(rk);
    const url = URL.createObjectURL(blob);
    // Giải mã xong ảnh mới rồi mới đổi -> không có khung hình trống (hết nhấp nháy)
    const pre = new Image(); pre.src = url;
    await pre.decode().catch(() => {});
    if (seq !== renderSeq) { URL.revokeObjectURL(url); return; }
    const old = im.url;
    im.url = url; im.thumbUrl = url;
    if (im.id === S.cur) {
      $("#imgAfter").src = url;
      if (!S.painting) clearPaint();
      requestAnimationFrame(computeHistogram);
      S.healPending = false;
    }
    const t = $$("#strip .thumb img")[S.images.indexOf(im)];
    if (t) t.src = url;
    if (old) setTimeout(() => URL.revokeObjectURL(old), 1500);
    busy(false);
  } catch (e) {
    if (seq !== renderSeq) return;
    if (e.message.startsWith("409")) return busy(false);
    if (e.name !== "AbortError") { busy(false); clearPaint(); S.healPending = false; toast("Lỗi xử lý: " + errText(e).slice(0, 160)); }
  }
}
async function renderOther(im) {
  try {
    const r = await api("/api/render", { json: { id: im.id, settings: im.settings } });
    const url = URL.createObjectURL(await r.blob());
    await new Promise((ok) => { const p = new Image(); p.onload = p.onerror = ok; p.src = url; });
    const old = im.url; im.url = url; im.thumbUrl = url;
    if (old) setTimeout(() => URL.revokeObjectURL(old), 1500);
    const t = $$("#strip .thumb img")[S.images.indexOf(im)];
    if (t) t.src = url;
  } catch {}
}

/* ------------------------------------------------------------------ zoom / pan / so sánh */
function applyTransform() {
  $("#frame").style.transform = `translate(${S.tx}px, ${S.ty}px) scale(${S.scale})`;
  $("#stage").classList.toggle("zoomed", S.zoomMode !== "fit");
}
function fitScale() {
  const im = cur(), st = $("#stage").getBoundingClientRect();
  return Math.max(0.02, Math.min((Math.max(st.width, 80) - 40) / im.pw, (Math.max(st.height, 80) - 40) / im.ph, 4));
}
function setZoom(mode, cx, cy) {
  const im = cur(); if (!im) return;
  const st = $("#stage").getBoundingClientRect();
  if (st.width < 10) return requestAnimationFrame(() => setZoom(mode, cx, cy));
  const fit = fitScale();
  if (mode === "fit") { S.scale = Math.min(fit, 4); S.tx = (st.width - im.pw * S.scale) / 2; S.ty = (st.height - im.ph * S.scale) / 2; }
  else {
    const ns = typeof mode === "number" ? mode : 1;
    cx = cx ?? st.width / 2; cy = cy ?? st.height / 2;
    const px = (cx - S.tx) / S.scale, py = (cy - S.ty) / S.scale;
    S.scale = ns; S.tx = cx - px * ns; S.ty = cy - py * ns;
  }
  S.zoomMode = mode === "fit" ? "fit" : "zoom";
  $$("#zoomSeg button").forEach((b) => b.classList.toggle("on", (b.dataset.zoom === "fit") === (S.zoomMode === "fit") && (b.dataset.zoom !== "1" || Math.abs(S.scale - 1) < 1e-3)));
  applyTransform();
  const z = $("#zoomPct"); if (z) z.textContent = Math.round(S.scale * (im.pw / im.w) * 100) + "%";
}
function setCompare(mode) {
  S.compare = mode;
  const f = $("#frame");
  f.classList.toggle("before", mode === "before");
  f.classList.toggle("split", mode === "split");
  f.style.setProperty("--split", S.split + "%");
  $$("#compareSeg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
}

function initCanvas() {
  const stage = $("#stage");
  let pan = null, splitDrag = false, stroke = null;
  const cursorEl = $("#brushCursor");
  const toImg = (e) => {
    const r = $("#frame").getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  };
  const moveCursor = (e) => {
    if (!S.brush.mode || S.space) { cursorEl.hidden = true; return; }
    const r = stage.getBoundingClientRect();
    const d = S.brush.size * S.scale;
    Object.assign(cursorEl.style, { left: e.clientX - r.left + "px", top: e.clientY - r.top + "px", width: d + "px", height: d + "px" });
    cursorEl.hidden = false;
  };
  moveCursor.last = null;
  const paintSeg = (a, b) => {
    const im = cur(), ctx = $("#paint").getContext("2d");
    ctx.strokeStyle = ctx.fillStyle = BRUSH_COLORS[stroke.m];
    ctx.lineWidth = S.brush.size; ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(a[0] * im.pw, a[1] * im.ph); ctx.lineTo(b[0] * im.pw, b[1] * im.ph); ctx.stroke();
  };
  // hai ngón tay = phóng to / thu nhỏ và kéo ảnh
  const fingers = new Map(); let pinch = null;
  const pinchInfo = () => {
    const [a, b] = [...fingers.values()], r = stage.getBoundingClientRect();
    return { d: Math.max(10, Math.hypot(a.x - b.x, a.y - b.y)), x: (a.x + b.x) / 2 - r.left, y: (a.y + b.y) / 2 - r.top };
  };
  stage.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") {
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (fingers.size === 2 && cur()) {
        if (stroke) { stroke = null; S.painting = false; clearPaint(); }
        pan = null; splitDrag = false; cursorEl.hidden = true; pinch = pinchInfo();
        fingers.forEach((_, id) => { try { stage.setPointerCapture(id); } catch {} });
      }
      if (fingers.size > 1) return;
    }
    if (e.target.closest(".split-line")) { splitDrag = true; stage.setPointerCapture(e.pointerId); return; }
    if (S.brush.mode && !S.space && e.button === 0 && cur()) {
      const im = cur(), p = toImg(e);
      stroke = { m: S.brush.mode, r: +((S.brush.size / 2) / Math.max(im.pw, im.ph)).toFixed(5), p: [p] };
      S.painting = true; stage.setPointerCapture(e.pointerId); paintSeg(p, p); return;
    }
    if (S.zoomMode === "fit" && !(S.brush.mode && S.space)) return;
    pan = { x: e.clientX - S.tx, y: e.clientY - S.ty }; stage.classList.add("panning"); stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (fingers.has(e.pointerId)) fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch) {
      if (fingers.size < 2) return;
      const n = pinchInfo(), max = 16 * (cur().w / cur().pw);
      const ns = Math.min(max, S.scale * (n.d / pinch.d));
      S.tx += n.x - pinch.x; S.ty += n.y - pinch.y;
      setZoom(Math.max(fitScale() * 0.7, ns), n.x, n.y); pinch = n; return;
    }
    if (splitDrag) {
      const r = $("#frame").getBoundingClientRect();
      S.split = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
      $("#frame").style.setProperty("--split", S.split + "%"); return;
    }
    moveCursor(e);
    if (stroke) {
      const im = cur(), p = toImg(e), q = stroke.p[stroke.p.length - 1];
      if (Math.hypot((p[0] - q[0]) * im.pw, (p[1] - q[1]) * im.ph) < Math.max(1.5, S.brush.size * 0.08)) return;
      paintSeg(q, p); stroke.p.push(p); return;
    }
    if (pan) { S.tx = e.clientX - pan.x; S.ty = e.clientY - pan.y; applyTransform(); }
  });
  stage.addEventListener("pointerleave", () => { if (!stroke) cursorEl.hidden = true; });
  const end = (e) => {
    fingers.delete(e.pointerId);
    if (pinch) {
      if (!fingers.size) { pinch = null; if (S.scale <= fitScale() * 1.02) setZoom("fit"); }
      return;
    }
    if (stroke) {
      const st = settings(), s2 = stroke; stroke = null; S.painting = false;
      s2.p = s2.p.map(([x, y]) => [+x.toFixed(5), +y.toFixed(5)]);
      st.strokes = [...(st.strokes || []), s2];
      if (s2.m === "heal") S.healPending = true;
      commit({ heal: "Xoá vật thể", keep: "Cọ giữ lại", erase: "Cọ xoá nền" }[s2.m]);
      renderTools(); scheduleRender(0);
    }
    pan = null; splitDrag = false; stage.classList.remove("panning");
  };
  stage.addEventListener("pointerup", end); stage.addEventListener("pointercancel", end);
  stage.addEventListener("dblclick", (e) => {
    if (e.target.closest(".split-line") || S.brush.mode) return;
    const r = stage.getBoundingClientRect();
    S.zoomMode === "fit" ? setZoom(1, e.clientX - r.left, e.clientY - r.top) : setZoom("fit");
  });
  // Cuộn chuột = zoom quanh con trỏ (pinch trên trackpad cũng vậy). Shift + cuộn = kéo ảnh.
  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!cur()) return;
    const r = stage.getBoundingClientRect();
    const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    if (e.shiftKey) {
      if (S.zoomMode !== "fit") { S.tx -= e.deltaX || dy; S.ty -= e.deltaX ? dy : 0; applyTransform(); }
      return;
    }
    const k = e.ctrlKey ? 0.012 : 0.0022;
    const fit = fitScale();
    let ns = S.scale * Math.exp(-Math.max(-300, Math.min(300, dy)) * k);
    ns = Math.min(16 * (cur().w / cur().pw), ns);
    if (ns <= fit * 1.001) return setZoom("fit");
    setZoom(ns, e.clientX - r.left, e.clientY - r.top);
    moveCursor(e);
  }, { passive: false });
  window.addEventListener("resize", () => S.zoomMode === "fit" && setZoom("fit"));

  // kéo thả tệp
  const canvas = $("#canvas");
  let depth = 0;
  window.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; canvas.classList.add("drag"); });
  window.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; canvas.classList.remove("drag"); } });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; canvas.classList.remove("drag"); importFiles(e.dataTransfer.files); });
}

/* ------------------------------------------------------------------ preset */
function applyPreset(name, s) {
  const st = settings(); if (!st) return;
  const touchesBg = Object.keys(s).some((k) => BG_KEYS.includes(k));
  [...PORTRAIT_KEYS, ...COLOR_KEYS].forEach((k) => (st[k] = S.defaults[k]));
  if (touchesBg) BG_KEYS.forEach((k) => (st[k] = S.defaults[k]));
  Object.assign(st, s);
  commit(`Preset: ${name}`); renderTools(); scheduleRender(0);
  $$(".preset").forEach((p) => p.classList.toggle("on", p.dataset.name === name));
}
function renderPresets() {
  const g = $("#builtinPresets"); g.innerHTML = "";
  BUILTIN.forEach((p) => {
    const b = el("button", { className: "preset" });
    b.dataset.name = p.name;
    b.innerHTML = `<span class="sw" style="background:${p.c}">${p.name.split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase()}</span><span class="nm">${p.name}</span>`;
    b.onclick = () => applyPreset(p.name, p.s);
    g.appendChild(b);
  });
  const u = $("#userPresets"); u.innerHTML = "";
  if (!S.userPresets.length) u.innerHTML = '<div class="empty-note">Chưa có preset. Chỉnh xong một ảnh rồi bấm “Lưu preset”.</div>';
  S.userPresets.forEach((p) => {
    const r = el("div", { className: "preset-row" }, `<span></span><button class="icon-btn" title="Xoá preset">${ICON_X}</button>`);
    r.querySelector("span").textContent = p.name;
    r.onclick = (e) => { if (!e.target.closest(".icon-btn")) applyPreset(p.name, p.settings); };
    r.querySelector(".icon-btn").onclick = async () => { S.userPresets = await (await api(`/api/presets/${encodeURIComponent(p.name)}`, { method: "DELETE" })).json(); renderPresets(); };
    u.appendChild(r);
  });
}
function prompt2(title, placeholder) {
  return new Promise((res) => {
    const m = $("#promptModal"), inp = $("#promptInput");
    $("#promptTitle").textContent = title; inp.placeholder = placeholder; inp.value = "";
    m.hidden = false; setTimeout(() => inp.focus(), 30);
    const done = (v) => { m.hidden = true; $("#promptOk").onclick = null; inp.onkeydown = null; res(v); };
    $("#promptOk").onclick = () => done(inp.value.trim());
    inp.onkeydown = (e) => { if (e.key === "Enter") done(inp.value.trim()); if (e.key === "Escape") done(""); };
    m.querySelector("[data-close]").onclick = () => done("");
  });
}
async function savePreset() {
  const st = settings(); if (!st) return toast("Hãy mở một ảnh trước");
  const name = await prompt2("Lưu preset", "Ví dụ: Cưới tông ấm");
  if (!name) return;
  const s = {}; [...PORTRAIT_KEYS, ...COLOR_KEYS].forEach((k) => { if (st[k] !== S.defaults[k]) s[k] = st[k]; });
  if (st.bg_mode !== "keep") BG_KEYS.forEach((k) => (s[k] = st[k]));
  S.userPresets = await (await api("/api/presets", { json: { name, settings: s } })).json();
  renderPresets(); toast(`Đã lưu preset “${name}”`);
}

/* ------------------------------------------------------------------ đồng bộ */
function syncTargets() {
  const sel = [...S.sel].filter((id) => id !== S.cur);
  return sel.length ? sel : S.images.filter((i) => i.id !== S.cur).map((i) => i.id);
}
function openSync() {
  const n = syncTargets().length;
  $("#syncDesc").textContent = S.sel.size > 1
    ? `Áp thông số của “${cur().name}” cho ${n} ảnh đã chọn.`
    : `Áp thông số của “${cur().name}” cho ${n} ảnh còn lại. (Giữ ⌘ và bấm ảnh ở dải dưới để chọn riêng.)`;
  const box = $("#syncChecks"); box.innerHTML = "";
  SYNC_GROUPS.forEach((g) => {
    const l = el("label", { className: "check" }, `<input type="checkbox" value="${g.id}" ${g.id === "bg" ? "" : "checked"}><span>${g.label}</span>`);
    box.appendChild(l);
  });
  $("#syncModal").hidden = false;
}
async function doSync() {
  const groups = $$("#syncChecks input:checked").map((c) => c.value);
  const keys = SYNC_GROUPS.filter((g) => groups.includes(g.id)).flatMap((g) => g.keys);
  const src = settings();
  const targets = syncTargets().map((id) => S.images.find((i) => i.id === id));
  targets.forEach((im) => {
    keys.forEach((k) => (im.settings[k] = clone(src[k])));
    im.hist = im.hist.slice(0, im.hi + 1); im.hist.push({ label: `Đồng bộ từ ${cur().name}`, s: clone(im.settings) }); im.hi = im.hist.length - 1;
    im.url = null;
  });
  $("#syncModal").hidden = true;
  renderStrip(); toast(`Đã đồng bộ ${targets.length} ảnh`);
  for (const im of targets) await renderOther(im);
}

/* ------------------------------------------------------------------ xuất */
const EX = { scope: "current", format: "jpg" };
function openExport() {
  if (!cur()) return;
  $("#exFolder").value = $("#exFolder").value || S.cfg.default_export;
  $("#exFolderRow").hidden = !!S.cfg.remote; $("#exDownload").hidden = true;
  $("#exProgress").hidden = true; $("#exStatus").textContent = ""; $("#exReveal").hidden = true; $("#exGo").disabled = false;
  $$("#exScope button")[1].disabled = S.sel.size < 2;
  if (EX.scope === "selected" && S.sel.size < 2) EX.scope = "current";
  segSet("#exScope", EX.scope); segSet("#exFormat", EX.format);
  const up = +(settings().upscale || 0);
  if (up) $("#exStatus").textContent = `Upscale AI ${up}× đang bật cho ảnh này — xuất sẽ lâu hơn (${fmtSec(((i) => i ? ((settings().up_engine || "diffusion") === "diffusion" && i.diffusion ? (up === 4 ? i.dsec4 : i.dsec2) : i.sec2) : 60)(cur().upInfo))} mỗi ảnh).`;
  $("#exportModal").hidden = false;
}
function segSet(sel, v) { $$(sel + " button").forEach((b) => b.classList.toggle("on", b.dataset.v === v)); }
async function doExport() {
  const ids = EX.scope === "current" ? [S.cur] : EX.scope === "selected" ? [...S.sel] : S.images.map((i) => i.id);
  const items = ids.map((id) => ({ id, settings: S.images.find((i) => i.id === id).settings }));
  const req = { items, format: EX.format, quality: +$("#exQuality").value, long_side: +$("#exSize").value, folder: $("#exFolder").value };
  $("#exGo").disabled = true; $("#exProgress").hidden = false; $("#exProgress i").style.width = "0";
  $("#exStatus").textContent = `Đang xuất 0/${items.length}…`;
  $("#exDownload").hidden = true;
  const failed = (e) => { $("#exGo").disabled = false; $("#exStatus").textContent = "Lỗi xuất ảnh: " + errText(e); };
  let job, miss = 0;
  try { job = (await (await api("/api/export", { json: req })).json()).job; } catch (e) { return failed(e); }
  const poll = async () => {
    let j;
    try { j = await (await api(`/api/export/${job}`)).json(); miss = 0; }
    catch (e) { return ++miss > 20 || /^4\d\d/.test(e.message) ? failed(e) : setTimeout(poll, 1500); }  // mất mạng thoáng qua: thử lại
    const frac = j.stage === "upscale" ? j.pct : 0;
    $("#exProgress i").style.width = ((j.done + frac) / j.total) * 100 + "%";
    $("#exStatus").textContent = j.stage === "upscale" && !j.finished
      ? `Ảnh ${j.done + 1}/${j.total}: đang upscale AI ${Math.round(j.pct * 100)}%…`
      : j.stage === "queue" && j.ahead ? `Đang chờ: còn ${j.ahead} việc phía trước (đã xuất ${j.done}/${j.total})…`
      : `Đang xuất ${j.done}/${j.total}…`;
    if (!j.finished) return setTimeout(poll, 400);
    $("#exGo").disabled = false;
    if (S.cfg.remote) {
      const n = j.files.length, a = $("#exDownload");
      $("#exStatus").textContent = `Đã xuất ${n} ảnh. Tệp được giữ trên máy chủ 1 giờ để tải về.` + (j.errors.length ? ` Lỗi: ${j.errors.join("; ")}` : "");
      if (n) {
        a.href = n > 1 ? `/api/export/${job}/zip` : `/api/export/${job}/file/0`; a.download = n > 1 ? "V-Creative.zip" : j.files[0];
        a.textContent = n > 1 ? `Tải về ${n} ảnh (ZIP)` : "Tải ảnh về"; a.hidden = false;
        if (!TOUCH) a.click();
      }
      return;
    }
    $("#exStatus").textContent = `Đã xuất ${j.files.length} ảnh vào ${j.folder}` + (j.errors.length ? ` · ${j.errors.length} lỗi` : "");
    $("#exReveal").hidden = !j.files.length;
    $("#exReveal").onclick = () => api("/api/reveal", { json: { paths: [j.folder] } });
  };
  poll();
}

/* ------------------------------------------------------------------ nơi xử lý: máy này / máy chủ riêng */
const homeUrl = () => { const p = sessionStorage.getItem("vcHome"); return p ? `http://127.0.0.1:${p}/` : ""; };
function goServer(url) { location.href = `${url}/#home=${location.port}`; }
function goHome() { location.href = homeUrl() + "#local"; }
function initPlace() {
  const m = /^#home=(\d{2,5})$/.exec(location.hash);  // mở từ cửa sổ app: nhớ đường quay về
  if (m) { sessionStorage.setItem("vcHome", m[1]); history.replaceState(null, "", "/"); }
  $("#loginHome").onclick = goHome;
  $("#placeBtn").onclick = openPlace;
  $("#loginForm").onsubmit = async (e) => {
    e.preventDefault();
    const err = $("#loginErr"), go = $("#loginGo"); err.hidden = true; go.disabled = true;
    try { await api("/api/login", { json: { name: $("#loginName").value, password: $("#loginPw").value } }); location.reload(); }
    catch (x) { err.textContent = errText(x); err.hidden = false; go.disabled = false; $("#loginPw").select(); }
  };
}
function showLogin() { $("#login").hidden = false; $("#loginHome").hidden = !homeUrl(); if (!TOUCH) $("#loginName").focus(); }
function updatePlace() {
  const c = S.cfg, b = $("#placeBtn");
  $("#placeLabel").textContent = c.remote ? "Máy chủ riêng" : "Máy này";
  b.classList.toggle("live", !!(c.remote || c.sharing));
  b.title = c.remote ? `Đang xử lý trên máy chủ ${location.host}` : c.sharing ? "Đang cho nhóm dùng máy này" : "Chọn nơi xử lý ảnh";
}
async function autoPlace() {
  // Lần trước chọn máy chủ: tự chuyển sang; máy chủ tắt thì dùng máy này
  const c = S.cfg;
  if (c.remote || !c.place) return false;
  if (location.hash === "#local") {
    history.replaceState(null, "", "/"); c.place.use = false;
    await api("/api/place", { json: { use: false } }).catch(() => {}); return false;
  }
  if (!c.place.use) return false;
  busy(true, "Đang kết nối máy chủ riêng…", 0);
  try { await api("/api/place", { json: { use: true } }); goServer(c.place.url); return true; }
  catch { toast("Không kết nối được máy chủ riêng, đang dùng máy này.", 5000); }
  busy(false); return false;
}
async function openPlace() {
  $("#placeModal").hidden = false;
  S.cfg.remote ? drawPlaceRemote() : await drawPlaceLocal();
}
const leaveOk = () => !S.images.length || confirm("Ảnh đang mở sẽ phải nhập lại sau khi đổi nơi xử lý. Tiếp tục?");
function drawPlaceRemote() {
  const b = $("#placeBody");
  b.innerHTML = `<p class="muted">Ảnh đang được xử lý trên máy chủ <b class="host"></b>, tài khoản <b class="who"></b>.</p>
    <p class="hint">Thành viên khác không thấy ảnh của bạn. Ảnh bị xoá khỏi máy chủ khi bạn gỡ ảnh hoặc sau 2 giờ không dùng; ảnh đã xuất được giữ 1 giờ.</p>
    <div class="row-btns"><button class="btn" id="plOut">Đăng xuất</button><button class="btn primary" id="plHome">Dùng máy này</button></div>`;
  b.querySelector(".host").textContent = location.host; b.querySelector(".who").textContent = S.cfg.user;
  $("#plHome").hidden = !homeUrl();
  $("#plHome").onclick = () => leaveOk() && goHome();
  $("#plOut").onclick = async () => { if (!leaveOk()) return; try { await api("/api/logout", { json: {} }); } catch {} location.reload(); };
}
async function drawPlaceLocal(secret) {
  const b = $("#placeBody"), s = await (await api("/api/share")).json(), pl = S.cfg.place;
  S.cfg.sharing = s.running; updatePlace();
  b.innerHTML = `<p class="muted small">Đang xử lý trên <b>máy này</b>. Nếu máy yếu, bạn có thể chuyển sang máy chủ riêng của nhóm.</p>
    <label class="field"><span>Địa chỉ máy chủ riêng</span><div class="folder-row"><input id="plUrl" placeholder="192.168.1.10:8765" spellcheck="false" autocapitalize="off"><button class="btn primary" id="plGo">Kết nối</button></div></label>
    <p class="err small" id="plErr" hidden></p>
    <hr><label class="check big"><input type="checkbox" id="shOn"> <b>Cho nhóm dùng máy này làm máy chủ</b></label>
    <p class="hint">Máy khác và điện thoại mở địa chỉ bên dưới bằng trình duyệt. Máy này phải bật, không ngủ và đang mở V-Creative.</p>
    <p class="err small" id="shErr" hidden></p><div id="shMore" hidden>
      <div class="group-title">Địa chỉ truy cập</div><div id="shAddr"></div>
      <div class="group-title">Thành viên</div><div class="preset-list" id="shUsers"></div>
      <div id="shSecret" class="secret" hidden></div>
      <div class="folder-row" style="margin-top:8px"><input id="shName" placeholder="Tên thành viên" maxlength="40" spellcheck="false"><button class="btn" id="shAdd">Thêm</button></div>
      <label class="check"><input type="checkbox" id="shCf"> Cho thành viên dùng CodeFormer (chỉ khi dùng phi thương mại)</label></div>`;
  $("#plUrl").value = pl?.url || "";
  const fail = (id) => (e) => { const x = $(id); x.textContent = errText(e); x.hidden = false; };
  $("#plGo").onclick = async () => {
    if (!leaveOk()) return;
    $("#plErr").hidden = true; $("#plGo").disabled = true;
    try { const p = await (await api("/api/place", { json: { url: $("#plUrl").value, use: true } })).json(); goServer(p.url); }
    catch (e) { fail("#plErr")(e); $("#plGo").disabled = false; }
  };
  const set = (json) => api("/api/share", { json }).then(() => drawPlaceLocal(), fail("#shErr"));
  $("#shOn").checked = s.enabled; $("#shOn").onchange = (e) => { e.target.disabled = true; set({ enabled: e.target.checked }); };
  $("#shCf").checked = s.codeformer; $("#shCf").onchange = (e) => set({ codeformer: e.target.checked });
  $("#shMore").hidden = !s.enabled;
  if (s.error) fail("#shErr")(new Error(s.error));
  s.addresses.forEach((a) => {
    const r = el("div", { className: "addr" });
    r.innerHTML = `<img alt="Mã QR"><div><b></b><span class="muted small"></span><button class="link">Sao chép</button></div>`;
    r.querySelector("img").src = "/api/share/qr?url=" + encodeURIComponent(a.url);
    r.querySelector("b").textContent = a.url;
    r.querySelector("span").textContent = a.kind === "lan" ? "Cùng mạng Wi-Fi / mạng nội bộ (chỉ dùng trên mạng tin cậy)" : "Tailscale: dùng được từ mọi nơi, đường truyền mã hoá";
    r.querySelector("button").onclick = () => copyText(a.url);
    $("#shAddr").appendChild(r);
  });
  if (!s.addresses.some((a) => a.kind === "tailscale"))
    $("#shAddr").insertAdjacentHTML("beforeend", '<p class="hint">Muốn dùng từ ngoài văn phòng: cài Tailscale trên máy này và trên thiết bị của thành viên, địa chỉ mới sẽ hiện ở đây. Không mở cổng trên modem.</p>');
  s.users.forEach((u) => {
    const r = el("div", { className: "preset-row member" });
    r.innerHTML = '<span></span><button class="link">Mật khẩu mới</button><button class="link danger">Xoá</button>';
    r.querySelector("span").textContent = u.name;
    const [pw, del] = r.querySelectorAll("button");
    pw.onclick = async () => { if (confirm(`Tạo mật khẩu mới cho ${u.name}? Mật khẩu cũ và các máy đang đăng nhập sẽ bị thoát.`)) api(`/api/share/users/${u.id}/reset`, { method: "POST" }).then((x) => x.json()).then(drawPlaceLocal, fail("#shErr")); };
    del.onclick = async () => { if (confirm(`Xoá thành viên ${u.name}? Ảnh đang mở và preset của người này trên máy chủ cũng bị xoá.`)) api(`/api/share/users/${u.id}`, { method: "DELETE" }).then(() => drawPlaceLocal(), fail("#shErr")); };
    $("#shUsers").appendChild(r);
  });
  if (!s.users.length) $("#shUsers").innerHTML = '<div class="empty-note">Chưa có ai. Thêm thành viên để tạo mật khẩu đăng nhập.</div>';
  if (secret?.password) {
    const x = $("#shSecret"); x.hidden = false;
    x.innerHTML = '<span>Mật khẩu của <b></b> (chỉ hiện một lần):</span><code></code><button class="link">Sao chép</button>';
    x.querySelector("b").textContent = secret.name; x.querySelector("code").textContent = secret.password;
    x.querySelector("button").onclick = () => copyText(secret.password);
  }
  const add = () => api("/api/share/users", { json: { name: $("#shName").value } }).then((x) => x.json()).then(drawPlaceLocal, fail("#shErr"));
  $("#shAdd").onclick = add; $("#shName").onkeydown = (e) => { if (e.key === "Enter") add(); };
}
function copyText(t) { navigator.clipboard.writeText(t).then(() => toast("Đã sao chép"), () => toast("Không sao chép được, hãy chọn và chép tay")); }

/* ------------------------------------------------------------------ khởi động */
async function init() {
  initPlace();
  let cfg;
  try { cfg = await (await api("/api/config")).json(); } catch (e) { if (!$("#login").hidden) return; throw e; }
  S.cfg = cfg; S.defaults = cfg.defaults;
  updatePlace();
  if (await autoPlace()) return;
  if (TOUCH) $("#fileInput").accept = "image/jpeg,image/png,image/webp";  // iPhone tự đổi HEIC sang JPEG
  try { S.userPresets = await (await api("/api/presets")).json(); } catch {}
  renderPresets(); renderTools(); updateChrome(); initCanvas();
  await refreshModels();
  if (!modelsHave("core")) downloadModels("core");

  $("#presetToggle").onclick = () => document.body.classList.toggle("show-left");
  $("#canvas").addEventListener("pointerdown", () => document.body.classList.remove("show-left"));
  $("#importBtn").onclick = importDialog; $("#importBtn2").onclick = importDialog;
  $("#fileInput").onchange = (e) => { importFiles(e.target.files); e.target.value = ""; };
  $("#bgFileInput").onchange = async (e) => {
    const f = e.target.files[0]; e.target.value = ""; if (!f || !settings()) return;
    const fd = new FormData(); fd.append("file", f);
    const { id } = await (await api("/api/bg_image", { method: "POST", body: fd })).json();
    S.bgThumbs[id] = URL.createObjectURL(f);
    settings().bg_image_id = id; commit("Ảnh nền mới"); renderTools(); scheduleRender(0);
  };
  $("#refFileInput").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f && settings()) uploadRef(f); };
  $$("#leftTabs button").forEach((b) => (b.onclick = () => {
    $$("#leftTabs button").forEach((x) => x.classList.toggle("on", x === b));
    $$(".left .tab-body").forEach((x) => (x.hidden = x.dataset.body !== b.dataset.tab));
  }));
  $$("#rightTabs button").forEach((b) => (b.onclick = () => { S.rightTab = b.dataset.tab; renderTools(); }));
  $$("#compareSeg button").forEach((b) => (b.onclick = () => setCompare(b.dataset.mode)));
  $$("#zoomSeg button").forEach((b) => (b.onclick = () => setZoom(b.dataset.zoom === "fit" ? "fit" : cur().w / cur().pw)));
  $("#undoBtn").onclick = () => goHistory(cur().hi - 1);
  $("#redoBtn").onclick = () => goHistory(cur().hi + 1);
  $("#savePresetBtn").onclick = savePreset;
  $("#selectAllBtn").onclick = () => { S.sel = new Set(S.images.map((i) => i.id)); renderStrip(); updateChrome(); };
  $("#syncBtn").onclick = openSync; $("#syncApply").onclick = doSync;
  $("#exportBtn").onclick = openExport; $("#exGo").onclick = doExport;
  $$("#exScope button").forEach((b) => (b.onclick = () => { EX.scope = b.dataset.v; segSet("#exScope", EX.scope); }));
  $$("#exFormat button").forEach((b) => (b.onclick = () => { EX.format = b.dataset.v; segSet("#exFormat", EX.format); $("#exQualityRow").hidden = EX.format !== "jpg"; }));
  $("#exQuality").oninput = (e) => { $("#exQualityVal").textContent = e.target.value; trackPct(e.target); };
  trackPct($("#exQuality"));
  $("#exChoose").onclick = async () => {
    if (!hasNative()) return toast("Nhập đường dẫn thư mục vào ô bên cạnh");
    const p = await window.pywebview.api.choose_folder(); if (p) $("#exFolder").value = p;
  };
  $$(".modal [data-close]").forEach((b) => (b.onclick = () => (b.closest(".modal").hidden = true)));
  $$(".modal").forEach((m) => m.addEventListener("pointerdown", (e) => { if (e.target === m) m.hidden = true; }));

  // phím tắt
  let held = null;
  window.addEventListener("keydown", (e) => {
    if (e.target.matches("input:not([type=range]), select")) return;
    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); if (cur()) goHistory(cur().hi + (e.shiftKey ? 1 : -1)); }
    else if (mod && e.key.toLowerCase() === "e") { e.preventDefault(); openExport(); }
    else if (mod && e.key.toLowerCase() === "o") { e.preventDefault(); importDialog(); }
    else if (mod && e.key === "0") { e.preventDefault(); setZoom("fit"); }
    else if (mod && e.key === "1") { e.preventDefault(); if (cur()) setZoom(cur().w / cur().pw); }
    else if ((e.key === "b" || e.key === "\\") && !e.repeat && cur()) { held = S.compare; setCompare("before"); }
    else if ((e.key === "[" || e.key === "]") && S.brush.mode) {
      S.brush.size = Math.max(4, Math.min(300, Math.round(S.brush.size * (e.key === "]" ? 1.15 : 1 / 1.15))));
      $$(".brush-size input").forEach((i) => { i.value = S.brush.size; i.oninput(); });
      const c = $("#brushCursor"); const d = S.brush.size * S.scale; c.style.width = c.style.height = d + "px";
    } else if (e.key === " " && S.brush.mode) { e.preventDefault(); if (!S.space) { S.space = true; $("#stage").classList.add("space"); $("#brushCursor").hidden = true; } }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const i = S.images.findIndex((x) => x.id === S.cur) + (e.key === "ArrowRight" ? 1 : -1);
      if (S.images[i]) { S.sel = new Set([S.images[i].id]); select(S.images[i].id); }
    } else if (e.key === "Escape") $$(".modal").forEach((m) => (m.hidden = true));
  });
  window.addEventListener("keyup", (e) => {
    if (e.key === " " && S.space) { S.space = false; $("#stage").classList.remove("space"); } if ((e.key === "b" || e.key === "\\") && held) { setCompare(held); held = null; } });
}
init();
