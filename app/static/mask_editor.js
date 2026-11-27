// Brush editor for the damage mask. Mounted with st.components.v2.
// data: {sig, image, mask, auto (data URLs; masks are white-on-black PNG), width, height}
// state sent to Python on "Apply mask": mask = PNG data URL, white = damage, same size as the image.
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const q = (s) => parentElement.querySelector(s);
  const root = q('.pr-edit');
  if (root._sig === data.sig) return;       // same photo and detector run: keep the user's unsaved strokes
  root._sig = data.sig;

  const view = q('canvas'), vctx = view.getContext('2d');
  const size = q('input.size'), sizeOut = q('.size-out'), zoom = q('select.zoom'), status = q('.status');
  const W = data.width, H = data.height;
  const make = () => { const c = document.createElement('canvas'); c.width = W; c.height = H; return c; };
  const paint = make(), tint = make();      // paint: white strokes on transparent
  const pctx = paint.getContext('2d', { willReadFrequently: true });
  view.width = W;
  view.height = H;

  let undo = [], drawing = false, last = null, cursor = null, erase = false;
  const photo = new Image();

  function redraw() {
    vctx.clearRect(0, 0, W, H);
    vctx.drawImage(photo, 0, 0, W, H);
    const t = tint.getContext('2d');
    t.globalCompositeOperation = 'source-over';
    t.clearRect(0, 0, W, H);
    t.drawImage(paint, 0, 0);
    t.globalCompositeOperation = 'source-in';
    t.fillStyle = '#ff2828';
    t.fillRect(0, 0, W, H);
    vctx.globalAlpha = 0.55;
    vctx.drawImage(tint, 0, 0);
    vctx.globalAlpha = 1;
    if (cursor) {
      vctx.lineWidth = Math.max(1, W / 500);
      vctx.strokeStyle = erase ? '#00e5ff' : '#ffffff';
      vctx.beginPath();
      vctx.arc(cursor.x, cursor.y, Number(size.value) / 2, 0, 2 * Math.PI);
      vctx.stroke();
    }
  }
  function loadMask(url) {
    const img = new Image();
    img.onload = () => {
      const tmp = make(), tctx = tmp.getContext('2d');
      tctx.drawImage(img, 0, 0, W, H);
      const px = tctx.getImageData(0, 0, W, H);
      for (let i = 0; i < px.data.length; i += 4) {
        const on = px.data[i] > 127 ? 255 : 0;
        px.data[i] = px.data[i + 1] = px.data[i + 2] = 255;
        px.data[i + 3] = on;
      }
      pctx.putImageData(px, 0, 0);
      redraw();
    };
    img.src = url;
  }
  const snapshot = () => { undo.push(pctx.getImageData(0, 0, W, H)); if (undo.length > 30) undo.shift(); };
  const dirty = () => { status.textContent = 'Changes not applied yet. Press "Apply mask".'; };
  const point = (e) => {
    const r = view.getBoundingClientRect();
    return { x: (e.clientX - r.left) * W / r.width, y: (e.clientY - r.top) * H / r.height };
  };
  function stroke(a, b) {
    pctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
    pctx.strokeStyle = '#ffffff';
    pctx.lineCap = 'round';
    pctx.lineJoin = 'round';
    pctx.lineWidth = Number(size.value);
    pctx.beginPath();
    pctx.moveTo(a.x, a.y);
    pctx.lineTo(b.x + 0.01, b.y);
    pctx.stroke();
    pctx.globalCompositeOperation = 'source-over';
  }
  view.onpointerdown = (e) => {
    view.setPointerCapture(e.pointerId);
    snapshot();
    drawing = true;
    last = cursor = point(e);
    stroke(last, last);
    dirty();
    redraw();
  };
  view.onpointermove = (e) => {
    cursor = point(e);
    if (drawing) { stroke(last, cursor); last = cursor; }
    redraw();
  };
  view.onpointerup = view.onpointercancel = () => { drawing = false; };
  view.onpointerleave = () => { if (!drawing) { cursor = null; redraw(); } };

  const setTool = (isErase) => {
    erase = isErase;
    q('[data-act="add"]').setAttribute('aria-pressed', String(!isErase));
    q('[data-act="erase"]').setAttribute('aria-pressed', String(isErase));
  };
  const doUndo = () => { const s = undo.pop(); if (s) { pctx.putImageData(s, 0, 0); dirty(); redraw(); } };
  q('[data-act="add"]').onclick = () => setTool(false);
  q('[data-act="erase"]').onclick = () => setTool(true);
  q('[data-act="undo"]').onclick = doUndo;
  q('[data-act="reset"]').onclick = () => { snapshot(); loadMask(data.auto); dirty(); };
  q('[data-act="clear"]').onclick = () => { snapshot(); pctx.clearRect(0, 0, W, H); dirty(); redraw(); };
  q('[data-act="apply"]').onclick = () => {
    const out = make(), octx = out.getContext('2d');
    octx.fillStyle = '#000000';
    octx.fillRect(0, 0, W, H);
    octx.drawImage(paint, 0, 0);
    setStateValue('mask', out.toDataURL('image/png'));
    status.textContent = 'Mask applied.';
  };
  size.oninput = () => { sizeOut.textContent = size.value + ' px'; redraw(); };
  zoom.onchange = () => { view.style.width = (100 * Number(zoom.value)) + '%'; };
  root.onkeydown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); doUndo(); }
    else if (e.key === '[') { size.value = Math.max(2, Number(size.value) - 2); size.oninput(); }
    else if (e.key === ']') { size.value = Math.min(80, Number(size.value) + 2); size.oninput(); }
    else if (e.key.toLowerCase() === 'e') setTool(true);
    else if (e.key.toLowerCase() === 'b') setTool(false);
  };

  setTool(false);
  view.style.width = (100 * Number(zoom.value)) + '%';
  status.textContent = '';
  photo.onload = () => loadMask(data.mask);
  photo.src = data.image;
}
