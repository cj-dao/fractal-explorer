// Interactive Gradient Handle Editor + 512x1 RGBA8 LUT texture generator.
// Supports adding, removing, dragging, recoloring, reversing, randomizing, and smooth/linear interpolation.

function hexToRgb(hex) {
  const clean = hex.replace('#', '');
  const full = clean.length === 3
    ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
    : clean;
  const num = parseInt(full, 16);
  return [
    (num >> 16) & 255,
    (num >> 8) & 255,
    num & 255,
  ];
}

function rgbToHex(r, g, b) {
  const toH = (v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  return `#${toH(r)}${toH(g)}${toH(b)}`;
}

function hslToHex(h, s, l) {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return rgbToHex((r + m) * 255, (g + m) * 255, (b + m) * 255);
}

/**
 * Sample sorted stops at position t in [0, 1] with smoothstep/cubic or linear interpolation.
 */
export function evaluateGradient(stops, t, interpolation = 'smooth') {
  if (!stops || stops.length === 0) return [0, 0, 0];
  const sorted = [...stops].sort((a, b) => a.pos - b.pos);
  if (t <= sorted[0].pos) return hexToRgb(sorted[0].color);
  if (t >= sorted[sorted.length - 1].pos) return hexToRgb(sorted[sorted.length - 1].color);

  let idx = 0;
  for (let i = 0; i < sorted.length - 1; i++) {
    if (t >= sorted[i].pos && t <= sorted[i + 1].pos) {
      idx = i;
      break;
    }
  }

  const s0 = sorted[idx];
  const s1 = sorted[idx + 1];
  const span = Math.max(1e-6, s1.pos - s0.pos);
  let f = (t - s0.pos) / span;

  if (interpolation === 'smooth') {
    // Cosine / Hermite smooth easing for silky, band-free gradients
    f = f * f * (3 - 2 * f);
  }

  const c0 = hexToRgb(s0.color);
  const c1 = hexToRgb(s1.color);

  return [
    c0[0] + (c1[0] - c0[0]) * f,
    c0[1] + (c1[1] - c0[1]) * f,
    c0[2] + (c1[2] - c0[2]) * f,
  ];
}

/**
 * Generate a 512x1 RGBA8 Uint8Array texture for WebGL2.
 */
export function buildGradientLUT(stops, interpolation = 'smooth', width = 512) {
  const lut = new Uint8Array(width * 4);
  for (let i = 0; i < width; i++) {
    const t = i / (width - 1);
    const [r, g, b] = evaluateGradient(stops, t, interpolation);
    lut[i * 4 + 0] = Math.max(0, Math.min(255, Math.round(r)));
    lut[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g)));
    lut[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b)));
    lut[i * 4 + 3] = 255;
  }
  return lut;
}

/**
 * Build CSS linear-gradient string for preset swatches & editor bar.
 */
export function stopsToCssGradient(stops) {
  const sorted = [...stops].sort((a, b) => a.pos - b.pos);
  const parts = sorted.map((s) => `${s.color} ${(s.pos * 100).toFixed(1)}%`);
  return `linear-gradient(90deg, ${parts.join(', ')})`;
}

export class GradientEditor {
  constructor(container, initialStops, onChange) {
    this.container = container;
    this.onChange = onChange;
    this.interpolation = 'smooth';
    this.stops = initialStops.map((s, idx) => ({ id: idx + 1, pos: s.pos, color: s.color }));
    this.nextId = this.stops.length + 1;
    this.selectedId = this.stops[0]?.id ?? null;
    this.draggingId = null;

    this._buildDOM();
    this._render();
  }

  _buildDOM() {
    this.container.innerHTML = `
      <div class="grad-editor">
        <div class="grad-bar-wrap" title="Click bar to add a handle; drag handles to move">
          <canvas class="grad-preview-canvas" width="280" height="28"></canvas>
          <div class="grad-handles-track"></div>
        </div>
        <div class="grad-stop-inspector">
          <div class="grad-stop-field">
            <label>Color</label>
            <div class="grad-color-combo">
              <input type="color" class="grad-color-input" />
              <input type="text" class="grad-hex-input" maxlength="7" spellcheck="false" />
            </div>
          </div>
          <div class="grad-stop-field grad-pos-field">
            <label>Pos <span class="grad-pos-val">0%</span></label>
            <input type="range" class="grad-pos-slider" min="0" max="100" step="0.5" />
          </div>
        </div>
        <div class="grad-actions">
          <button type="button" class="btn-chip" data-act="add" title="Add gradient handle">+ Stop</button>
          <button type="button" class="btn-chip btn-danger" data-act="remove" title="Remove selected handle">Delete</button>
          <button type="button" class="btn-chip" data-act="reverse" title="Reverse gradient">Reverse</button>
          <button type="button" class="btn-chip" data-act="random" title="Generate harmonious palette">Random</button>
          <button type="button" class="btn-chip" data-act="interp" title="Toggle smooth vs linear interpolation">Smooth</button>
        </div>
      </div>
    `;

    this.barWrap = this.container.querySelector('.grad-bar-wrap');
    this.canvas = this.container.querySelector('.grad-preview-canvas');
    this.ctx = this.canvas.getContext('2d');
    this.track = this.container.querySelector('.grad-handles-track');
    this.colorInput = this.container.querySelector('.grad-color-input');
    this.hexInput = this.container.querySelector('.grad-hex-input');
    this.posSlider = this.container.querySelector('.grad-pos-slider');
    this.posVal = this.container.querySelector('.grad-pos-val');
    this.btnRemove = this.container.querySelector('[data-act="remove"]');
    this.btnInterp = this.container.querySelector('[data-act="interp"]');

    // Click on preview canvas to add a handle at clicked position
    this.canvas.addEventListener('pointerdown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const pos = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const [r, g, b] = evaluateGradient(this.stops, pos, this.interpolation);
      const color = rgbToHex(r, g, b);
      const newStop = { id: this.nextId++, pos, color };
      this.stops.push(newStop);
      this.selectedId = newStop.id;
      this.draggingId = newStop.id;
      this._render();
      this._emit();
    });

    // Global drag handlers for smooth handle dragging
    window.addEventListener('pointermove', (e) => {
      if (this.draggingId === null) return;
      const stop = this.stops.find((s) => s.id === this.draggingId);
      if (!stop) return;
      const rect = this.canvas.getBoundingClientRect();
      const pos = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      stop.pos = Math.round(pos * 1000) / 1000;
      this._render();
      this._emit();
    });

    window.addEventListener('pointerup', () => {
      this.draggingId = null;
    });

    // Color picker & hex input
    this.colorInput.addEventListener('input', () => {
      const stop = this._selectedStop();
      if (!stop) return;
      stop.color = this.colorInput.value;
      this.hexInput.value = stop.color.toUpperCase();
      this._render();
      this._emit();
    });

    this.hexInput.addEventListener('change', () => {
      const stop = this._selectedStop();
      if (!stop) return;
      let val = this.hexInput.value.trim();
      if (!val.startsWith('#')) val = '#' + val;
      if (/^#[0-9a-fA-F]{6}$/.test(val)) {
        stop.color = val.toLowerCase();
        this._render();
        this._emit();
      } else {
        this.hexInput.value = stop.color.toUpperCase();
      }
    });

    // Position slider
    this.posSlider.addEventListener('input', () => {
      const stop = this._selectedStop();
      if (!stop) return;
      stop.pos = parseFloat(this.posSlider.value) / 100;
      this._render();
      this._emit();
    });

    // Action buttons
    this.container.querySelector('[data-act="add"]').addEventListener('click', () => {
      const sel = this._selectedStop();
      let pos = 0.5;
      if (sel) {
        pos = sel.pos < 0.85 ? Math.min(0.98, sel.pos + 0.12) : Math.max(0.02, sel.pos - 0.12);
      }
      const [r, g, b] = evaluateGradient(this.stops, pos, this.interpolation);
      const newStop = { id: this.nextId++, pos, color: rgbToHex(r, g, b) };
      this.stops.push(newStop);
      this.selectedId = newStop.id;
      this._render();
      this._emit();
    });

    this.btnRemove.addEventListener('click', () => this.removeSelected());

    this.container.querySelector('[data-act="reverse"]').addEventListener('click', () => {
      for (const s of this.stops) {
        s.pos = Math.round((1 - s.pos) * 1000) / 1000;
      }
      this._render();
      this._emit();
    });

    this.container.querySelector('[data-act="random"]').addEventListener('click', () => {
      const baseHue = Math.random() * 360;
      const spread = 140 + Math.random() * 140;
      const darkBase = hslToHex(baseHue, 0.65, 0.06);
      const c1 = hslToHex((baseHue + spread * 0.28) % 360, 0.8, 0.34);
      const c2 = hslToHex((baseHue + spread * 0.62) % 360, 0.88, 0.58);
      const c3 = hslToHex((baseHue + spread * 0.92) % 360, 0.9, 0.82);
      const c4 = hslToHex((baseHue + spread * 1.25) % 360, 0.72, 0.36);
      this.setStops([
        { pos: 0.0, color: darkBase },
        { pos: 0.22, color: c1 },
        { pos: 0.48, color: c2 },
        { pos: 0.70, color: c3 },
        { pos: 0.86, color: c4 },
        { pos: 1.0, color: darkBase },
      ]);
      this._emit();
    });

    this.btnInterp.addEventListener('click', () => {
      this.interpolation = this.interpolation === 'smooth' ? 'linear' : 'smooth';
      this._render();
      this._emit();
    });
  }

  _selectedStop() {
    return this.stops.find((s) => s.id === this.selectedId) || this.stops[0] || null;
  }

  removeSelected() {
    if (this.stops.length <= 2) return;
    const idx = this.stops.findIndex((s) => s.id === this.selectedId);
    if (idx === -1) return;
    this.stops.splice(idx, 1);
    this.selectedId = this.stops[Math.max(0, idx - 1)].id;
    this._render();
    this._emit();
  }

  setStops(stops, interpolation = this.interpolation) {
    this.interpolation = interpolation;
    this.stops = stops.map((s) => ({ id: this.nextId++, pos: s.pos, color: s.color }));
    this.selectedId = this.stops[0]?.id ?? null;
    this._render();
  }

  getState() {
    const sorted = [...this.stops].sort((a, b) => a.pos - b.pos);
    return {
      stops: sorted.map((s) => ({ pos: s.pos, color: s.color })),
      interpolation: this.interpolation,
      lut: buildGradientLUT(sorted, this.interpolation, 512),
    };
  }

  _emit() {
    if (this.onChange) {
      this.onChange(this.getState());
    }
  }

  _render() {
    // Draw live smooth/linear preview bar onto canvas
    const w = this.canvas.width;
    const h = this.canvas.height;
    const img = this.ctx.createImageData(w, h);
    const lut = buildGradientLUT(this.stops, this.interpolation, w);
    for (let y = 0; y < h; y++) {
      img.data.set(lut, y * w * 4);
    }
    this.ctx.putImageData(img, 0, 0);

    // Render draggable handles
    this.track.innerHTML = '';
    const sorted = [...this.stops].sort((a, b) => a.pos - b.pos);
    for (const stop of sorted) {
      const handle = document.createElement('button');
      handle.type = 'button';
      handle.className = 'grad-handle' + (stop.id === this.selectedId ? ' selected' : '');
      handle.style.left = `${(stop.pos * 100).toFixed(2)}%`;
      handle.style.setProperty('--stop-color', stop.color);
      handle.title = `${stop.color.toUpperCase()} (${Math.round(stop.pos * 100)}%) — Drag to move, double-click to remove`;

      handle.addEventListener('pointerdown', (e) => {
        e.stopPropagation();
        this.selectedId = stop.id;
        this.draggingId = stop.id;
        this._render();
      });

      handle.addEventListener('dblclick', (e) => {
        e.stopPropagation();
        this.selectedId = stop.id;
        this.removeSelected();
      });

      this.track.appendChild(handle);
    }

    // Update inspector inputs for selected stop
    const sel = this._selectedStop();
    if (sel) {
      this.colorInput.value = sel.color;
      this.hexInput.value = sel.color.toUpperCase();
      this.posSlider.value = (sel.pos * 100).toFixed(1);
      this.posVal.textContent = `${Math.round(sel.pos * 100)}%`;
    }
    this.btnRemove.disabled = this.stops.length <= 2;
    this.btnInterp.textContent = this.interpolation === 'smooth' ? 'Smooth' : 'Linear';
  }
}
