// Before/after viewer with synchronised zoom and pan. Mounted with st.components.v2.
// data: {before, after (data URLs), width, height (pixels of both images)}
export default function (component) {
  const { data, parentElement } = component;
  const q = (s) => parentElement.querySelector(s);
  const root = q('.pr-view'), stage = q('.stage'), beforePane = q('.pane.before');
  const imgA = q('img.after'), imgB = q('img.before-img');
  const line = q('.line'), knob = q('.knob'), pos = q('input.pos'), label = q('.zoom-label');

  // View state survives Streamlit reruns; it resets only when the pictures change.
  const sig = data.before.length + ':' + data.after.length + ':' + data.after.slice(-48);
  if (!root._st || root._st.sig !== sig) {
    root._st = { sig, z: 1, fx: 0, fy: 0, pos: 50 };   // fx, fy: offset as a fraction of the stage size
    imgA.src = data.after;
    imgB.src = data.before;
  }
  const st = root._st;
  const ratio = data.width / data.height;
  // Fit both portrait and landscape: never wider than the column, never taller than 72% of the window.
  stage.style.width = 'min(100%, calc(72vh * ' + ratio + '))';
  stage.style.aspectRatio = data.width + ' / ' + data.height;

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  function draw() {
    st.fx = clamp(st.fx, 1 - st.z, 0);
    st.fy = clamp(st.fy, 1 - st.z, 0);
    const t = 'translate(' + (st.fx * stage.clientWidth) + 'px,' + (st.fy * stage.clientHeight) + 'px) scale(' + st.z + ')';
    imgA.style.transform = t;
    imgB.style.transform = t;
    beforePane.style.clipPath = 'inset(0 ' + (100 - st.pos) + '% 0 0)';
    line.style.left = st.pos + '%';
    knob.style.left = st.pos + '%';
    pos.value = st.pos;
    label.textContent = Math.round(st.z * 100) + '%';
    stage.style.touchAction = st.z > 1 ? 'none' : 'pan-y';
    stage.classList.toggle('zoomed', st.z > 1);
  }
  function zoomTo(z, cx, cy) {                       // cx, cy: fixed point as a fraction of the stage
    const nz = clamp(z, 1, 8);
    st.fx = cx - (cx - st.fx) * (nz / st.z);
    st.fy = cy - (cy - st.fy) * (nz / st.z);
    st.z = nz;
    draw();
  }
  const frac = (e) => {
    const r = stage.getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height, w: r.width, h: r.height };
  };

  const pointers = new Map();
  let mode = null, last = null, pinch = 0;
  stage.onpointerdown = (e) => {
    stage.setPointerCapture(e.pointerId);
    const p = frac(e);
    pointers.set(e.pointerId, p);
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = Math.hypot((a.x - b.x) * a.w, (a.y - b.y) * a.h);
      mode = 'pinch';
      return;
    }
    const nearLine = Math.abs(p.x - st.pos / 100) * p.w < 28;
    mode = (st.z === 1 || nearLine) ? 'slide' : 'pan';
    last = p;
    if (mode === 'slide') { st.pos = clamp(p.x * 100, 0, 100); draw(); }
  };
  stage.onpointermove = (e) => {
    if (!pointers.has(e.pointerId)) return;
    const p = frac(e);
    pointers.set(e.pointerId, p);
    if (mode === 'pinch' && pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot((a.x - b.x) * a.w, (a.y - b.y) * a.h);
      if (pinch > 0) zoomTo(st.z * d / pinch, (a.x + b.x) / 2, (a.y + b.y) / 2);
      pinch = d;
    } else if (mode === 'slide') {
      st.pos = clamp(p.x * 100, 0, 100);
      draw();
    } else if (mode === 'pan') {
      st.fx += p.x - last.x;
      st.fy += p.y - last.y;
      last = p;
      draw();
    }
  };
  stage.onpointerup = stage.onpointercancel = (e) => {
    pointers.delete(e.pointerId);
    if (pointers.size === 0) mode = null;
  };
  // Ctrl + wheel zooms; a plain wheel keeps scrolling the page.
  stage.onwheel = (e) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    const p = frac(e);
    zoomTo(st.z * (e.deltaY < 0 ? 1.2 : 1 / 1.2), p.x, p.y);
  };
  stage.onkeydown = (e) => {
    const pan = { ArrowLeft: [0.08, 0], ArrowRight: [-0.08, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
    if (e.key === '+' || e.key === '=') zoomTo(st.z * 1.4, 0.5, 0.5);
    else if (e.key === '-') zoomTo(st.z / 1.4, 0.5, 0.5);
    else if (e.key === '0') { st.z = 1; st.fx = 0; st.fy = 0; draw(); }
    else if (pan && st.z > 1) { st.fx += pan[0]; st.fy += pan[1]; draw(); }
    else return;
    e.preventDefault();
  };
  pos.oninput = () => { st.pos = Number(pos.value); draw(); };
  q('[data-act="in"]').onclick = () => zoomTo(st.z * 1.4, 0.5, 0.5);
  q('[data-act="out"]').onclick = () => zoomTo(st.z / 1.4, 0.5, 0.5);
  q('[data-act="fit"]').onclick = () => { st.z = 1; st.fx = 0; st.fy = 0; st.pos = 50; draw(); };

  const observer = new ResizeObserver(draw);
  observer.observe(stage);
  imgA.onload = draw;
  draw();
  return () => observer.disconnect();
}
