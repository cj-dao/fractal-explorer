// Main Application Controller
// Coordinates arbitrary-precision camera, viewport caching, Web Worker orbit/BLA pipeline,
// WebGL2 progressive Bayer renderer, interactive gradient editor, and navigation controls.

import {
  feFromNumber,
  feFromPow10,
  feDiv,
  feMul,
  feScale,
  feLog10,
  feToNumber,
  feNormalize,
  formatZoom,
} from './math/floatexp.js';

import {
  requiredPrecisionBits,
  bfFromNumber,
  bfFromFloatExp,
  bfFromDecimal,
  bfToDecimal,
  bfToFloatExp,
  bfRescale,
} from './math/bigfixed.js';

import { FractalRenderer } from './gpu/renderer.js';
import { GRADIENT_PRESETS, BOOKMARKS } from './ui/presets.js';
import { GradientEditor, stopsToCssGradient } from './ui/gradientEditor.js';

const BASE_SCALE = 3.0; // Height of viewport in complex plane at zoom = 1x
const PERTURB_ZOOM_THRESHOLD = 2000; // Automatically switch to Perturbation + BLA at >= 2,000x zoom
const MAX_ITER_LIMIT = 10000000; // 10M iterations max (ref orbit safely bounded by GPU MAX_TEXTURE_SIZE)
const AUTO_ITER_LIMIT = 2000000;

function roundIterSlider(raw) {
  if (raw < 10000) return Math.round(raw / 10) * 10;
  if (raw < 100000) return Math.round(raw / 100) * 100;
  if (raw < 1000000) return Math.round(raw / 1000) * 1000;
  return Math.round(raw / 10000) * 10000;
}

function hexToRgb01(hex) {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

class FractalExplorerApp {
  constructor() {
    this.canvas = document.getElementById('fractal-canvas');
    this.boxRectEl = document.getElementById('box-zoom-rect');
    this.renderer = new FractalRenderer(this.canvas);

    // CPU Web Worker for arbitrary-precision reference orbit, Newton-Raphson & BLA tree
    this.worker = new Worker(new URL('./worker/orbitWorker.js', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (e) => this._onWorkerMessage(e.data);
    this.worker.onerror = (err) => {
      console.error('Orbit worker error:', err);
      this.showToast('Worker error: ' + err.message);
    };
    this.jobId = 0;
    this.workerBusy = false;

    // Dual-viewport state (Mandelbrot plane + Julia plane, arbitrary precision BigFixed + FloatExp)
    this.juliaMode = false;
    this.mandelViewport = this._makeViewport('-0.5', '0', 0.0);
    this.juliaViewport = this._makeViewport('0', '0', 0.0);

    // Lightweight Mandelbrot PiP Navigator (lazy-initialized on first entry to Julia mode)
    this.pipEl = document.getElementById('mandelbrot-pip');
    this.pipHeaderEl = document.getElementById('pip-header');
    this.pipCanvasWrap = document.getElementById('pip-canvas-wrap');
    this.pipCanvas = document.getElementById('pip-canvas');
    this.pipZoomEl = document.getElementById('pip-zoom');
    this.pipCoordEl = document.getElementById('pip-coord-readout');
    this.pipRenderer = null;
    this.pipWorker = null;
    this.pipJobId = 0;
    this.pipWorkerBusy = false;
    this.pipGestureActive = false;
    this.pipWheelDebounce = null;
    this.pipMorphThrottle = 0;
    this.pipExpanded = false;

    // Navigation history (active main viewport)
    this.history = [];
    this.historyIndex = -1;

    // Render & engine settings
    this.settings = {
      maxIter: 600,
      autoIter: true,
      resolutionScale: 1.0,
      aaSamples: 1,
      renderStyle: 'progressive', // 'progressive' | 'batch'
      useBLA: true,
      useNewton: true,
      forcePerturb: false,
      cycleGrad: false,
      boxZoomMode: false,
    };

    // Last CPU pipeline info for telemetry
    this.lastOrbitInfo = null;
    this.lastRenderMode = 'direct';

    // Interaction state
    this.isDragging = false;
    this.isBoxDragging = false;
    this.dragStartX = 0;
    this.dragStartY = 0;
    this.dragStartViewport = null;
    this.wheelDebounceTimer = null;
    this.isGestureActive = false;
    this.pointers = new Map();
    this.pinchStartDist = 0;
    this.pinchStartViewport = null;
    this.pinchCenterX = 0;
    this.pinchCenterY = 0;

    this._initUI();
    this._initInputHandlers();
    this._initPipHandlers();
    this._handleResize();

    // Restore from URL hash if present, else start at Overview
    if (!this._loadFromHash()) {
      this._pushHistory();
      this.requestRender({ immediate: true });
    }

    this._lastFrameTime = performance.now();
    requestAnimationFrame((t) => this._loop(t));
  }

  get viewport() {
    return this.juliaMode ? this.juliaViewport : this.mandelViewport;
  }

  set viewport(vp) {
    if (this.juliaMode) {
      this.juliaViewport = vp;
    } else {
      this.mandelViewport = vp;
    }
  }

  _makeViewport(reStr, imStr, zoomLog10) {
    // scale = BASE_SCALE / 10^zoomLog10
    const scaleFE = feDiv(feFromNumber(BASE_SCALE), feFromPow10(zoomLog10));
    const precision = requiredPrecisionBits(scaleFE);
    return {
      centerRe: bfFromDecimal(reStr, precision),
      centerIm: bfFromDecimal(imStr, precision),
      scaleFE,
      precision,
    };
  }

  _cloneViewport(vp) {
    return {
      centerRe: vp.centerRe,
      centerIm: vp.centerIm,
      scaleFE: { m: vp.scaleFE.m, e: vp.scaleFE.e },
      precision: vp.precision,
    };
  }

  _getZoomFE(vp = this.viewport) {
    return feDiv(feFromNumber(BASE_SCALE), vp.scaleFE);
  }

  _getZoomLog10(vp = this.viewport) {
    return feLog10(this._getZoomFE(vp));
  }

  _ensureViewportPrecision(vp) {
    const needed = requiredPrecisionBits(vp.scaleFE);
    if (needed !== vp.precision) {
      vp.centerRe = bfRescale(vp.centerRe, vp.precision, needed);
      vp.centerIm = bfRescale(vp.centerIm, vp.precision, needed);
      vp.precision = needed;
    }
  }

  _computeAutoMaxIter(zoomLog10) {
    if (zoomLog10 <= 0.5) return 600;
    // Smooth heuristic: grows super-linearly with zoom depth so deep features stay rich
    const raw = Math.round(600 + 220 * Math.pow(Math.max(0, zoomLog10), 1.38));
    return Math.min(AUTO_ITER_LIMIT, Math.max(500, Math.round(raw / 50) * 50));
  }

  // ==========================================================================
  // UI Setup & Bindings
  // ==========================================================================
  _initUI() {
    // Fractal Mode Switcher (Mandelbrot | Julia) in HUD & Dock
    this.modeSwitchBtns = document.querySelectorAll('#ctrl-fractal-mode button');
    this.modeSwitchBtns.forEach((btn) => {
      btn.addEventListener('click', () => this.setFractalMode(btn.dataset.mode === 'julia'));
    });

    // Tabs
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabPanels = document.querySelectorAll('.tab-panel');
    tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        tabBtns.forEach((b) => b.classList.toggle('active', b === btn));
        tabPanels.forEach((p) => p.classList.toggle('active', p.dataset.panel === target));
        if (target === 'explore') {
          this._syncCoordInputs();
        }
      });
    });

    // Drawer toggle
    this.drawerEl = document.getElementById('inspector-drawer');
    document.getElementById('btn-toggle-drawer').addEventListener('click', () => {
      this.drawerEl.classList.toggle('collapsed');
    });

    // Gradient Editor
    const initialPreset = GRADIENT_PRESETS[0];
    this.activePresetId = initialPreset.id;
    this.gradEditor = new GradientEditor(
      document.getElementById('gradient-editor-mount'),
      initialPreset.stops,
      (state) => {
        this.activePresetId = null;
        this._highlightPreset(null);
        this.renderer.updateGradientTexture(state.lut);
        this.renderer.setShaderParams({});
        this.renderer.display();
        this._syncPipShaders(state.lut);
      }
    );
    this.renderer.updateGradientTexture(this.gradEditor.getState().lut);

    // Presets Grid
    const presetsGrid = document.getElementById('presets-grid');
    this.presetCards = new Map();
    for (const preset of GRADIENT_PRESETS) {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'preset-card' + (preset.id === this.activePresetId ? ' active' : '');
      card.innerHTML = `
        <div class="preset-swatch" style="background: ${stopsToCssGradient(preset.stops)}"></div>
        <span class="preset-name">${preset.name}</span>
      `;
      card.addEventListener('click', () => {
        this.activePresetId = preset.id;
        this._highlightPreset(preset.id);
        this.gradEditor.setStops(preset.stops, preset.interpolation || 'smooth');
        const lut = this.gradEditor.getState().lut;
        this.renderer.updateGradientTexture(lut);
        this.renderer.setShaderParams({});
        this.renderer.display();
        this._syncPipShaders(lut);
      });
      presetsGrid.appendChild(card);
      this.presetCards.set(preset.id, card);
    }

    // Shader sliders
    const gradScaleEl = document.getElementById('ctrl-grad-scale');
    const gradScaleVal = document.getElementById('val-grad-scale');
    gradScaleEl.addEventListener('input', () => {
      const val = Math.pow(10, parseFloat(gradScaleEl.value));
      gradScaleVal.textContent = `${val.toFixed(2)}×`;
      this.renderer.setShaderParams({ gradScale: val });
      this.renderer.display();
      this._syncPipShaders();
    });

    this.gradOffsetEl = document.getElementById('ctrl-grad-offset');
    this.gradOffsetVal = document.getElementById('val-grad-offset');
    this.gradOffsetEl.addEventListener('input', () => {
      const val = parseFloat(this.gradOffsetEl.value);
      this.gradOffsetVal.textContent = val.toFixed(2);
      this.renderer.setShaderParams({ gradOffset: val });
      this.renderer.display();
      this._syncPipShaders();
    });

    this.btnCycleGrad = document.getElementById('btn-cycle-grad');
    this.btnCycleGrad.addEventListener('click', () => {
      this.settings.cycleGrad = !this.settings.cycleGrad;
      this.btnCycleGrad.classList.toggle('active', this.settings.cycleGrad);
    });

    this._bindSegmented('ctrl-color-curve', (val) => {
      this.renderer.setShaderParams({ colorCurve: parseInt(val, 10) });
      this.renderer.display();
      this._syncPipShaders();
    });

    this._bindSegmented('ctrl-wrap-mode', (val) => {
      this.renderer.setShaderParams({ wrapMode: parseInt(val, 10) });
      this.renderer.display();
      this._syncPipShaders();
    });

    const reliefEl = document.getElementById('ctrl-relief');
    const reliefVal = document.getElementById('val-relief');
    reliefEl.addEventListener('input', () => {
      const val = parseFloat(reliefEl.value);
      reliefVal.textContent = `${Math.round(val * 100)}%`;
      this.renderer.setShaderParams({ relief: val });
      this.renderer.display();
    });

    const reliefRadEl = document.getElementById('ctrl-relief-radius');
    const reliefRadVal = document.getElementById('val-relief-radius');
    reliefRadEl.addEventListener('input', () => {
      const val = Math.pow(10, parseFloat(reliefRadEl.value));
      reliefRadVal.textContent = `${val.toFixed(2)}×`;
      this.renderer.setShaderParams({ reliefRadius: val });
      this.renderer.display();
    });

    const lightAngleEl = document.getElementById('ctrl-light-angle');
    const lightAngleVal = document.getElementById('val-light-angle');
    lightAngleEl.addEventListener('input', () => {
      const deg = parseFloat(lightAngleEl.value);
      lightAngleVal.textContent = `${Math.round(deg)}°`;
      this.renderer.setShaderParams({ lightAngle: (deg * Math.PI) / 180 });
      this.renderer.display();
    });

    const interiorEl = document.getElementById('ctrl-interior-color');
    interiorEl.addEventListener('input', () => {
      this.renderer.setShaderParams({ interiorColor: hexToRgb01(interiorEl.value) });
      this.renderer.display();
      this._syncPipShaders();
    });

    // Render controls
    this.maxIterSlider = document.getElementById('ctrl-max-iter');
    this.maxIterNum = document.getElementById('ctrl-max-iter-num');
    this.autoIterEl = document.getElementById('ctrl-auto-iter');

    const applyMaxIter = (val) => {
      const limit = Math.min(MAX_ITER_LIMIT, this.renderer.maxRefLen || MAX_ITER_LIMIT);
      const clamped = Math.max(50, Math.min(limit, Math.round(val)));
      this.settings.maxIter = clamped;
      this.settings.autoIter = false;
      this.autoIterEl.checked = false;
      this.maxIterNum.value = clamped;
      this.maxIterSlider.value = Math.log10(clamped).toFixed(3);
      this.requestRender({ immediate: true, sameViewport: true });
    };

    this.maxIterSlider.addEventListener('input', () => {
      const val = roundIterSlider(Math.pow(10, parseFloat(this.maxIterSlider.value)));
      this.maxIterNum.value = Math.min(MAX_ITER_LIMIT, val);
    });
    this.maxIterSlider.addEventListener('change', () => {
      const val = roundIterSlider(Math.pow(10, parseFloat(this.maxIterSlider.value)));
      applyMaxIter(val);
    });
    this.maxIterNum.addEventListener('change', () => {
      applyMaxIter(parseInt(this.maxIterNum.value, 10) || 600);
    });
    this.autoIterEl.addEventListener('change', () => {
      this.settings.autoIter = this.autoIterEl.checked;
      if (this.settings.autoIter) {
        this._syncAutoMaxIter();
        this.requestRender({ immediate: true, sameViewport: true });
      }
    });

    this._bindSegmented('ctrl-res-scale', (val) => {
      this.settings.resolutionScale = parseFloat(val);
      this._handleResize();
      this.requestRender({ immediate: true });
    });

    this._bindSegmented('ctrl-aa', (val) => {
      this.settings.aaSamples = parseInt(val, 10);
      this.requestRender({ immediate: true });
    });

    this._bindSegmented('ctrl-render-style', (val) => {
      this.settings.renderStyle = val;
      this.renderer.captureVisualCache(this.viewport);
      this.requestRender({ immediate: true });
    });

    document.getElementById('ctrl-use-bla').addEventListener('change', (e) => {
      this.settings.useBLA = e.target.checked;
      this.requestRender({ immediate: true });
    });

    document.getElementById('ctrl-use-newton').addEventListener('change', (e) => {
      this.settings.useNewton = e.target.checked;
      this.requestRender({ immediate: true });
    });

    document.getElementById('ctrl-force-perturb').addEventListener('change', (e) => {
      this.settings.forcePerturb = e.target.checked;
      this.requestRender({ immediate: true });
    });

    // Bookmarks list
    const bmList = document.getElementById('bookmarks-list');
    for (const bm of BOOKMARKS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'bookmark-btn';
      btn.innerHTML = `
        <div class="bookmark-top">
          <span class="bookmark-name">${bm.name}</span>
          <span class="bookmark-badge">${bm.badge}</span>
        </div>
        <div class="bookmark-desc">${bm.desc}</div>
      `;
      btn.addEventListener('click', () => this.jumpToBookmark(bm));
      bmList.appendChild(btn);
    }

    // Coordinate form
    this.inputCoordRe = document.getElementById('input-coord-re');
    this.inputCoordIm = document.getElementById('input-coord-im');
    this.inputCoordZoom = document.getElementById('input-coord-zoom');

    document.getElementById('btn-go-coords').addEventListener('click', () => {
      const reStr = this.inputCoordRe.value.trim();
      const imStr = this.inputCoordIm.value.trim();
      const zoomLog10 = parseFloat(this.inputCoordZoom.value);
      if (!reStr || !imStr || !Number.isFinite(zoomLog10)) {
        this.showToast('Invalid coordinates or zoom depth');
        return;
      }
      this.renderer.captureVisualCache(this.viewport);
      this.viewport = this._makeViewport(reStr, imStr, Math.max(-1, zoomLog10));
      if (this.settings.autoIter) this._syncAutoMaxIter();
      this._pushHistory();
      this.requestRender({ immediate: true });
    });

    document.getElementById('btn-copy-coords').addEventListener('click', () => {
      this._syncCoordInputs();
      const text = `Re: ${this.inputCoordRe.value}\nIm: ${this.inputCoordIm.value}\nZoom: 10^${this.inputCoordZoom.value}`;
      navigator.clipboard?.writeText(text).then(
        () => this.showToast('Coordinates copied to clipboard'),
        () => this.showToast('Copied coordinates')
      );
    });

    // Dock buttons
    document.getElementById('btn-home').addEventListener('click', () => {
      if (this.juliaMode) {
        this.renderer.captureVisualCache(this.juliaViewport);
        this.juliaViewport = this._makeViewport('0', '0', 0.0);
        this._pushHistory();
        this._syncCoordInputs();
        this.requestRender({ immediate: true });
        this.showToast('Reset Julia viewport');
      } else {
        this.jumpToBookmark(BOOKMARKS[0]);
      }
    });
    this.btnBack = document.getElementById('btn-back');
    this.btnForward = document.getElementById('btn-forward');
    this.btnBack.addEventListener('click', () => this.goHistory(-1));
    this.btnForward.addEventListener('click', () => this.goHistory(1));

    document.getElementById('btn-zoom-in').addEventListener('click', () => {
      this._zoomCenter(0.35);
    });
    document.getElementById('btn-zoom-out').addEventListener('click', () => {
      this._zoomCenter(2.8);
    });

    this.btnBoxZoom = document.getElementById('btn-box-zoom');
    this.btnBoxZoom.addEventListener('click', () => {
      this.settings.boxZoomMode = !this.settings.boxZoomMode;
      this.btnBoxZoom.classList.toggle('active', this.settings.boxZoomMode);
      this.canvas.classList.toggle('box-zooming', this.settings.boxZoomMode);
    });

    this.btnToggleJulia = document.getElementById('btn-toggle-julia');
    this.btnToggleJulia.addEventListener('click', () => this.setFractalMode(!this.juliaMode));

    document.getElementById('btn-export-png').addEventListener('click', () => this.exportPNG());
    document.getElementById('btn-share-url').addEventListener('click', () => this.copyShareURL());

    const restoreBtn = document.getElementById('btn-restore-ui');
    const toggleZen = () => {
      const zen = document.body.classList.toggle('zen-mode');
      restoreBtn.classList.toggle('hidden', !zen);
    };
    document.getElementById('btn-hide-ui').addEventListener('click', toggleZen);
    restoreBtn.addEventListener('click', toggleZen);

    // HUD references
    this.hudZoom = document.getElementById('hud-zoom');
    this.hudPass = document.getElementById('hud-pass');
    this.hudIters = document.getElementById('hud-iters');
    this.hudBadge = document.getElementById('hud-engine-badge');
    this.hudProgressFill = document.getElementById('hud-progress-fill');

    // Telemetry references
    this.teleEngine = document.getElementById('tele-engine');
    this.telePrec = document.getElementById('tele-prec');
    this.teleOrbit = document.getElementById('tele-orbit');
    this.telePeriod = document.getElementById('tele-period');
    this.teleBla = document.getElementById('tele-bla');
    this.teleCpuMs = document.getElementById('tele-cpu-ms');
    this.teleGpuMs = document.getElementById('tele-gpu-ms');
    this.teleCache = document.getElementById('tele-cache');
  }

  _bindSegmented(id, onChange) {
    const el = document.getElementById(id);
    const btns = el.querySelectorAll('button');
    btns.forEach((b) => {
      b.addEventListener('click', () => {
        btns.forEach((x) => x.classList.toggle('active', x === b));
        onChange(b.dataset.val);
      });
    });
  }

  _highlightPreset(presetId) {
    for (const [id, card] of this.presetCards.entries()) {
      card.classList.toggle('active', id === presetId);
    }
  }

  _syncAutoMaxIter() {
    const zLog = this._getZoomLog10();
    const iter = this._computeAutoMaxIter(zLog);
    this.settings.maxIter = iter;
    this.maxIterNum.value = iter;
    this.maxIterSlider.value = Math.log10(iter).toFixed(3);
  }

  _syncCoordInputs() {
    const zLog = this._getZoomLog10();
    const digits = Math.max(12, Math.ceil(Math.max(0, zLog)) + 8);
    this.inputCoordRe.value = bfToDecimal(this.viewport.centerRe, this.viewport.precision, digits);
    this.inputCoordIm.value = bfToDecimal(this.viewport.centerIm, this.viewport.precision, digits);
    this.inputCoordZoom.value = zLog.toFixed(2);
  }

  // ==========================================================================
  // Input Handlers (Cached 60fps Pan, Wheel Zoom, Pinch Zoom, Box Zoom, Keys)
  // ==========================================================================
  _initInputHandlers() {
    window.addEventListener('resize', () => {
      if (this._handleResize()) {
        this.requestRender({ immediate: true });
      }
    });

    // Pointer down (Pan, Box Zoom, or Touch Pinch)
    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.button === 2) return; // Right-click handled by contextmenu
      this.canvas.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this.pointers.size === 2) {
        // Begin 2-finger pinch zoom
        this.isDragging = false;
        this.isBoxDragging = false;
        this.isGestureActive = true;
        this.renderer.captureVisualCache(this.viewport);
        const pts = [...this.pointers.values()];
        this.pinchStartDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        this.pinchCenterX = 0.5 * (pts[0].x + pts[1].x);
        this.pinchCenterY = 0.5 * (pts[0].y + pts[1].y);
        this.pinchStartViewport = this._cloneViewport(this.viewport);
        return;
      }

      if (e.shiftKey || this.settings.boxZoomMode) {
        this.isBoxDragging = true;
        this.dragStartX = e.clientX;
        this.dragStartY = e.clientY;
        this.boxRectEl.classList.remove('hidden');
        this._updateBoxRect(e.clientX, e.clientY);
        return;
      }

      // Begin cached pan drag
      this.isDragging = true;
      this.isGestureActive = true;
      this.dragStartX = e.clientX;
      this.dragStartY = e.clientY;
      this.dragStartViewport = this._cloneViewport(this.viewport);
      this.canvas.classList.add('dragging');
      this.renderer.captureVisualCache(this.viewport);
      // Pause compute while actively dragging so pan stays locked at 60fps
      this._cancelWorker();
      this.renderer.pauseRender();
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.pointers.has(e.pointerId)) return;
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this.pointers.size === 2 && this.pinchStartDist > 0) {
        const pts = [...this.pointers.values()];
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const cx = 0.5 * (pts[0].x + pts[1].x);
        const cy = 0.5 * (pts[0].y + pts[1].y);
        const factor = this.pinchStartDist / Math.max(10, dist);
        const vp = this._cloneViewport(this.pinchStartViewport);
        this._applyZoomToViewport(vp, this.pinchCenterX, this.pinchCenterY, factor);
        this._applyPanToViewport(vp, cx - this.pinchCenterX, cy - this.pinchCenterY);
        this.viewport = vp;
        this.renderer.drawCachedPreview(this.viewport);
        this._updateHUD();
        return;
      }

      if (this.isBoxDragging) {
        this._updateBoxRect(e.clientX, e.clientY);
        return;
      }

      if (this.isDragging) {
        const dx = e.clientX - this.dragStartX;
        const dy = e.clientY - this.dragStartY;
        const vp = this._cloneViewport(this.dragStartViewport);
        this._applyPanToViewport(vp, dx, dy);
        this.viewport = vp;
        // 60fps cached viewport transform!
        this.renderer.drawCachedPreview(this.viewport);
        this._updateHUD();
      }
    });

    const endPointer = (e) => {
      this.pointers.delete(e.pointerId);

      if (this.isBoxDragging) {
        this.isBoxDragging = false;
        this.boxRectEl.classList.add('hidden');
        const w = Math.abs(e.clientX - this.dragStartX);
        const h = Math.abs(e.clientY - this.dragStartY);
        if (w > 12 && h > 12) {
          this._commitBoxZoom(this.dragStartX, this.dragStartY, e.clientX, e.clientY);
        }
        if (this.settings.boxZoomMode) {
          this.settings.boxZoomMode = false;
          this.btnBoxZoom.classList.remove('active');
          this.canvas.classList.remove('box-zooming');
        }
        return;
      }

      if (this.isDragging && this.pointers.size === 0) {
        this.isDragging = false;
        this.isGestureActive = false;
        this.canvas.classList.remove('dragging');
        const dx = e.clientX - this.dragStartX;
        const dy = e.clientY - this.dragStartY;
        if (Math.hypot(dx, dy) > 1.5) {
          // Snap pan to exact integer compute pixels so GPU cache reprojection reuses 100% of overlapping pixels!
          const vp = this._cloneViewport(this.dragStartViewport);
          this._applyPanToViewport(vp, dx, dy, true);
          this.viewport = vp;
          this._pushHistory();
          this.requestRender({ immediate: true });
        } else {
          // Resume if user barely clicked
          this.requestRender({ immediate: true });
        }
        return;
      }

      if (this.pinchStartDist > 0 && this.pointers.size < 2) {
        this.pinchStartDist = 0;
        this.isGestureActive = false;
        if (this.settings.autoIter) this._syncAutoMaxIter();
        this._pushHistory();
        this.requestRender({ immediate: true });
      }
    };

    this.canvas.addEventListener('pointerup', endPointer);
    this.canvas.addEventListener('pointercancel', endPointer);

    // Wheel zoom centered at cursor (instant 60fps cached zoom + debounced progressive render!)
    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        if (!this.isGestureActive) {
          this.renderer.captureVisualCache(this.viewport);
          this.isGestureActive = true;
          this._cancelWorker();
          this.renderer.pauseRender();
        }
        // Smooth multiplicative zoom factor
        const delta = Math.max(-180, Math.min(180, e.deltaY));
        const factor = Math.pow(1.0018, delta);
        this._applyZoomToViewport(this.viewport, e.clientX, e.clientY, factor);
        this.renderer.drawCachedPreview(this.viewport);
        this._updateHUD();

        clearTimeout(this.wheelDebounceTimer);
        this.wheelDebounceTimer = setTimeout(() => {
          this.isGestureActive = false;
          if (this.settings.autoIter) this._syncAutoMaxIter();
          this._pushHistory();
          this.requestRender({ immediate: true });
        }, 120);
      },
      { passive: false }
    );

    // Double-click to zoom in 4x (Alt + double-click to zoom out 4x)
    this.canvas.addEventListener('dblclick', (e) => {
      e.preventDefault();
      this.renderer.captureVisualCache(this.viewport);
      const factor = e.altKey ? 4.0 : 0.25;
      this._applyZoomToViewport(this.viewport, e.clientX, e.clientY, factor);
      this.renderer.drawCachedPreview(this.viewport);
      if (this.settings.autoIter) this._syncAutoMaxIter();
      this._pushHistory();
      this.requestRender({ immediate: true });
    });

    // Right-click to zoom out 2.5x cleanly
    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      this.renderer.captureVisualCache(this.viewport);
      this._applyZoomToViewport(this.viewport, e.clientX, e.clientY, 2.5);
      this.renderer.drawCachedPreview(this.viewport);
      if (this.settings.autoIter) this._syncAutoMaxIter();
      this._pushHistory();
      this.requestRender({ immediate: true });
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === 'h' || e.key === 'H') {
        document.getElementById('btn-hide-ui').click();
      } else if (e.key === 'i' || e.key === 'I') {
        this.drawerEl.classList.toggle('collapsed');
      } else if (e.key === 'j' || e.key === 'J') {
        this.setFractalMode(!this.juliaMode);
      } else if (e.key === 'r' || e.key === 'R') {
        document.getElementById('btn-home').click();
      } else if (e.key === '[') {
        this.goHistory(-1);
      } else if (e.key === ']') {
        this.goHistory(1);
      } else if (e.key === '=' || e.key === '+') {
        this._zoomCenter(0.4);
      } else if (e.key === '-' || e.key === '_') {
        this._zoomCenter(2.5);
      } else if (e.key === 's' || e.key === 'S') {
        this.exportPNG();
      } else if (e.key === ' ') {
        e.preventDefault();
        this.settings.cycleGrad = !this.settings.cycleGrad;
        this.btnCycleGrad.classList.toggle('active', this.settings.cycleGrad);
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        this.gradEditor.removeSelected();
      }
    });
  }

  _applyPanToViewport(vp, cssDx, cssDy, snapToComputePixels = false) {
    const rect = this.canvas.getBoundingClientRect();
    let dxComp = (cssDx / rect.width) * this.renderer.screenW;
    let dyComp = (cssDy / rect.height) * this.renderer.screenH;
    if (snapToComputePixels) {
      dxComp = Math.round(dxComp);
      dyComp = Math.round(dyComp);
    }
    const pixStepFE = feNormalize(vp.scaleFE.m / this.renderer.screenH, vp.scaleFE.e);
    const deltaReFE = feScale(pixStepFE, -dxComp);
    const deltaImFE = feScale(pixStepFE, dyComp);
    vp.centerRe += bfFromFloatExp(deltaReFE, vp.precision);
    vp.centerIm += bfFromFloatExp(deltaImFE, vp.precision);
  }

  _applyZoomToViewport(vp, clientX, clientY, factor) {
    const rect = this.canvas.getBoundingClientRect();
    const aspect = rect.width / rect.height;
    const normX = (clientX - rect.left) / rect.width - 0.5;
    const normY = 0.5 - (clientY - rect.top) / rect.height;

    const newScaleFE = feScale(vp.scaleFE, factor);
    // Clamp max zoom out so viewport height <= 16
    if (feLog10(newScaleFE) > 1.2) return;

    const shiftFactor = 1.0 - factor;
    const dReFE = feScale(vp.scaleFE, normX * aspect * shiftFactor);
    const dImFE = feScale(vp.scaleFE, normY * shiftFactor);

    vp.scaleFE = newScaleFE;
    this._ensureViewportPrecision(vp);
    vp.centerRe += bfFromFloatExp(dReFE, vp.precision);
    vp.centerIm += bfFromFloatExp(dImFE, vp.precision);
  }

  _zoomCenter(factor) {
    const rect = this.canvas.getBoundingClientRect();
    this.renderer.captureVisualCache(this.viewport);
    this._applyZoomToViewport(
      this.viewport,
      rect.left + rect.width * 0.5,
      rect.top + rect.height * 0.5,
      factor
    );
    this.renderer.drawCachedPreview(this.viewport);
    if (this.settings.autoIter) this._syncAutoMaxIter();
    this._pushHistory();
    this.requestRender({ immediate: true });
  }

  _updateBoxRect(curX, curY) {
    const x = Math.min(this.dragStartX, curX);
    const y = Math.min(this.dragStartY, curY);
    const w = Math.abs(curX - this.dragStartX);
    const h = Math.abs(curY - this.dragStartY);
    this.boxRectEl.style.left = `${x}px`;
    this.boxRectEl.style.top = `${y}px`;
    this.boxRectEl.style.width = `${w}px`;
    this.boxRectEl.style.height = `${h}px`;
  }

  _commitBoxZoom(x0, y0, x1, y1) {
    const rect = this.canvas.getBoundingClientRect();
    const cx = 0.5 * (x0 + x1);
    const cy = 0.5 * (y0 + y1);
    const bw = Math.abs(x1 - x0);
    const bh = Math.abs(y1 - y0);
    const factor = Math.max(bw / rect.width, bh / rect.height);
    if (factor < 1e-4) return;

    this.renderer.captureVisualCache(this.viewport);
    // First move center to box center, then scale
    const aspect = rect.width / rect.height;
    const normX = (cx - rect.left) / rect.width - 0.5;
    const normY = 0.5 - (cy - rect.top) / rect.height;
    const dReFE = feScale(this.viewport.scaleFE, normX * aspect);
    const dImFE = feScale(this.viewport.scaleFE, normY);
    this.viewport.scaleFE = feScale(this.viewport.scaleFE, factor);
    this._ensureViewportPrecision(this.viewport);
    this.viewport.centerRe += bfFromFloatExp(dReFE, this.viewport.precision);
    this.viewport.centerIm += bfFromFloatExp(dImFE, this.viewport.precision);

    this.renderer.drawCachedPreview(this.viewport);
    if (this.settings.autoIter) this._syncAutoMaxIter();
    this._pushHistory();
    this.requestRender({ immediate: true });
  }

  _handleResize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    return this.renderer.resize(w, h, this.settings.resolutionScale);
  }

  // ==========================================================================
  // History, Bookmarks, Sharing & Export
  // ==========================================================================
  _pushHistory() {
    this.history = this.history.slice(0, this.historyIndex + 1);
    this.history.push(this._cloneViewport(this.viewport));
    if (this.history.length > 60) {
      this.history.shift();
    }
    this.historyIndex = this.history.length - 1;
    this._updateHistoryButtons();
  }

  goHistory(delta) {
    const next = this.historyIndex + delta;
    if (next < 0 || next >= this.history.length) return;
    this.renderer.captureVisualCache(this.viewport);
    this.historyIndex = next;
    this.viewport = this._cloneViewport(this.history[this.historyIndex]);
    this._updateHistoryButtons();
    if (this.settings.autoIter) this._syncAutoMaxIter();
    this.requestRender({ immediate: true });
  }

  _updateHistoryButtons() {
    this.btnBack.disabled = this.historyIndex <= 0;
    this.btnForward.disabled = this.historyIndex >= this.history.length - 1;
  }

  jumpToBookmark(bm) {
    if (this.juliaMode) {
      if (this.pipRenderer) this.pipRenderer.captureVisualCache(this.mandelViewport);
      this.mandelViewport = this._makeViewport(bm.re, bm.im, bm.zoomLog10);
      this.renderer.captureVisualCache(this.juliaViewport);
      this.juliaViewport = this._makeViewport('0', '0', 0.0);
      if (bm.maxIter) {
        this.settings.maxIter = bm.maxIter;
        this.maxIterNum.value = bm.maxIter;
        this.maxIterSlider.value = Math.log10(bm.maxIter).toFixed(3);
      }
      this._pushHistory();
      this._syncCoordInputs();
      this._updatePipHUD();
      this._requestPipRender();
      this.requestRender({ immediate: true });
      this.showToast(`Julia set at c = ${bm.name}`);
      return;
    }

    this.renderer.captureVisualCache(this.viewport);
    this.viewport = this._makeViewport(bm.re, bm.im, bm.zoomLog10);
    if (bm.maxIter) {
      this.settings.maxIter = bm.maxIter;
      this.maxIterNum.value = bm.maxIter;
      this.maxIterSlider.value = Math.log10(bm.maxIter).toFixed(3);
    }
    this._pushHistory();
    this._syncCoordInputs();
    this.requestRender({ immediate: true });
    this.showToast(`Jumped to ${bm.name}`);
  }

  exportPNG() {
    this.renderer.display();
    const url = this.canvas.toDataURL('image/png');
    const a = document.createElement('a');
    const zLog = Math.max(0, this._getZoomLog10()).toFixed(1);
    const prefix = this.juliaMode ? 'julia' : 'mandelbrot';
    a.download = `${prefix}-1e${zLog}.png`;
    a.href = url;
    a.click();
    this.showToast('Saved PNG snapshot');
  }

  copyShareURL() {
    const zLog = this._getZoomLog10();
    const digits = Math.max(12, Math.ceil(Math.max(0, zLog)) + 8);
    const obj = {
      re: bfToDecimal(this.viewport.centerRe, this.viewport.precision, digits),
      im: bfToDecimal(this.viewport.centerIm, this.viewport.precision, digits),
      z: zLog.toFixed(3),
      iter: String(this.settings.maxIter),
    };
    if (this.juliaMode) {
      const czLog = this._getZoomLog10(this.mandelViewport);
      const cDigits = Math.max(12, Math.ceil(Math.max(0, czLog)) + 8);
      obj.mode = 'julia';
      obj.cre = bfToDecimal(this.mandelViewport.centerRe, this.mandelViewport.precision, cDigits);
      obj.cim = bfToDecimal(this.mandelViewport.centerIm, this.mandelViewport.precision, cDigits);
      obj.cz = czLog.toFixed(3);
    }
    const params = new URLSearchParams(obj);
    const url = `${window.location.origin}${window.location.pathname}#${params.toString()}`;
    window.history.replaceState(null, '', `#${params.toString()}`);
    navigator.clipboard?.writeText(url).then(
      () => this.showToast('Shareable deep-zoom URL copied'),
      () => this.showToast('Updated URL hash')
    );
  }

  _loadFromHash() {
    const hash = window.location.hash.replace(/^#/, '');
    if (!hash) return false;
    try {
      const p = new URLSearchParams(hash);
      const re = p.get('re');
      const im = p.get('im');
      const z = parseFloat(p.get('z'));
      if (!re || !im || !Number.isFinite(z)) return false;
      const iter = parseInt(p.get('iter'), 10);
      if (iter >= 50 && iter <= MAX_ITER_LIMIT) {
        this.settings.maxIter = iter;
        this.maxIterNum.value = iter;
        this.maxIterSlider.value = Math.log10(iter).toFixed(3);
      }
      if (p.get('mode') === 'julia' && p.get('cre') && p.get('cim')) {
        const cz = parseFloat(p.get('cz')) || 0;
        this.mandelViewport = this._makeViewport(p.get('cre'), p.get('cim'), cz);
        this.juliaViewport = this._makeViewport(re, im, z);
        this.setFractalMode(true, { keepJuliaViewport: true });
        return true;
      }
      this.mandelViewport = this._makeViewport(re, im, z);
      this._pushHistory();
      this.requestRender({ immediate: true });
      return true;
    } catch {
      return false;
    }
  }

  showToast(message) {
    const el = document.getElementById('toast');
    el.textContent = message;
    el.classList.remove('hidden');
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => el.classList.add('hidden'), 2200);
  }

  // ==========================================================================
  // Julia Set Mode & Lightweight Interactive Mandelbrot PiP Navigator
  // ==========================================================================
  setFractalMode(enableJulia, { keepJuliaViewport = false } = {}) {
    if (this.juliaMode === enableJulia && !keepJuliaViewport) return;
    this.juliaMode = enableJulia;

    this.modeSwitchBtns.forEach((b) =>
      b.classList.toggle('active', (b.dataset.mode === 'julia') === enableJulia)
    );
    this.btnToggleJulia.classList.toggle('active', enableJulia);

    this.renderer.pauseRender();
    this._cancelWorker();
    this.renderer.cacheViewport = null; // Avoid blending Mandelbrot cache onto Julia canvas or vice versa

    if (enableJulia) {
      this.pipEl.classList.remove('hidden');
      this._ensurePipInitialized();
      this._resizePip();
      this._syncPipShaders(this.gradEditor.getState().lut);
      if (!keepJuliaViewport && !this._hasEnteredJuliaOnce) {
        this.juliaViewport = this._makeViewport('0', '0', 0.0);
        this._hasEnteredJuliaOnce = true;
      }
      this._updatePipHUD();
      this._requestPipRender();
      this.showToast('Julia Set mode — drag Mandelbrot window to morph c');
    } else {
      this.pipEl.classList.add('hidden');
      this._cancelPipWorker();
      if (this.pipRenderer) this.pipRenderer.pauseRender();
      this.showToast('Returned to Mandelbrot view');
    }

    this.history = [];
    this.historyIndex = -1;
    this._pushHistory();
    this._syncCoordInputs();
    this.requestRender({ immediate: true });
  }

  _ensurePipInitialized() {
    if (this.pipRenderer) return;
    this.pipRenderer = new FractalRenderer(this.pipCanvas);
    this.pipWorker = new Worker(new URL('./worker/orbitWorker.js', import.meta.url), {
      type: 'module',
    });
    this.pipWorker.onmessage = (e) => this._onPipWorkerMessage(e.data);
  }

  _resizePip() {
    if (!this.pipRenderer || this.pipEl.classList.contains('hidden')) return;
    const rect = this.pipCanvasWrap.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width || (this.pipExpanded ? 368 : 262)));
    const h = Math.max(90, Math.round(rect.height || (this.pipExpanded ? 258 : 184)));
    // Always run PiP at compact 1.0x CSS pixels (no DPR/SSAA overhead!)
    this.pipRenderer.resize(w, h, 1.0);
    // Keep canvas backing buffer compact too so PiP display pass is nearly free
    this.pipCanvas.width = w;
    this.pipCanvas.height = h;
  }

  _syncPipShaders(lut = null) {
    if (!this.pipRenderer) return;
    if (lut) this.pipRenderer.updateGradientTexture(lut);
    const p = this.renderer.shaderParams;
    this.pipRenderer.setShaderParams({
      gradScale: p.gradScale,
      gradOffset: p.gradOffset,
      colorCurve: p.colorCurve,
      wrapMode: p.wrapMode,
      relief: 0.0, // Skip 3D relief in PiP to minimize overhead
      interiorColor: p.interiorColor,
    });
    if (this.juliaMode && !this.pipGestureActive) {
      this.pipRenderer.display();
    }
  }

  _updatePipHUD() {
    if (!this.juliaMode) return;
    const zFE = this._getZoomFE(this.mandelViewport);
    this.pipZoomEl.textContent = formatZoom(zFE);
    const zLog = feLog10(zFE);
    const digits = Math.min(18, Math.max(5, Math.ceil(Math.max(0, zLog)) + 4));
    const reStr = bfToDecimal(this.mandelViewport.centerRe, this.mandelViewport.precision, digits);
    const imStr = bfToDecimal(this.mandelViewport.centerIm, this.mandelViewport.precision, digits);
    const sign = imStr.startsWith('-') ? ' - ' : ' + ';
    const imAbs = imStr.startsWith('-') ? imStr.slice(1) : imStr;
    this.pipCoordEl.textContent = `c = ${reStr}${sign}${imAbs}i`;
  }

  _cancelPipWorker() {
    this.pipJobId++;
    if (this.pipWorkerBusy && this.pipWorker) {
      this.pipWorker.postMessage({ type: 'cancel', jobId: this.pipJobId });
      this.pipWorkerBusy = false;
    }
  }

  _requestPipRender() {
    if (!this.juliaMode || !this.pipRenderer) return;
    this._cancelPipWorker();
    this._ensureViewportPrecision(this.mandelViewport);

    const zLog = this._getZoomLog10(this.mandelViewport);
    const zoomNum = feToNumber(this._getZoomFE(this.mandelViewport));
    // Keep PiP iteration budget crisp yet lightweight
    const pipMaxIter = Math.min(this.settings.maxIter, Math.max(400, this._computeAutoMaxIter(zLog)));
    const needsPerturb = zoomNum >= PERTURB_ZOOM_THRESHOLD;

    if (!needsPerturb) {
      this.pipRenderer.startRender({
        viewport: this.mandelViewport,
        mode: 'direct',
        maxIter: pipMaxIter,
        aaSamples: 1,
        renderStyle: 'progressive',
        useBLA: false,
        juliaMode: false,
      });
      return;
    }

    this.pipWorkerBusy = true;
    const myJob = ++this.pipJobId;
    const aspect = this.pipCanvas.width / Math.max(1, this.pipCanvas.height);
    const boxRadiusFE = feScale(this.mandelViewport.scaleFE, 0.5 * Math.hypot(aspect, 1.0));

    this.pipRenderer.pauseRender();
    this.pipRenderer.drawCachedPreview(this.mandelViewport);

    this.pipWorker.postMessage({
      type: 'compute',
      jobId: myJob,
      centerRe: this.mandelViewport.centerRe,
      centerIm: this.mandelViewport.centerIm,
      precision: this.mandelViewport.precision,
      maxIter: pipMaxIter,
      maxRefLen: Math.min(250000, this.pipRenderer.maxRefLen),
      boxRadiusFE,
      useNewton: this.settings.useNewton,
      useBLA: this.settings.useBLA,
    });
  }

  _onPipWorkerMessage(msg) {
    if (msg.jobId !== this.pipJobId || !this.juliaMode) return;
    if (msg.type === 'result') {
      this.pipWorkerBusy = false;
      const zLog = this._getZoomLog10(this.mandelViewport);
      const pipMaxIter = Math.min(this.settings.maxIter, Math.max(400, this._computeAutoMaxIter(zLog)));
      this.pipRenderer.startRender({
        viewport: this.mandelViewport,
        mode: 'perturbation',
        maxIter: pipMaxIter,
        aaSamples: 1,
        renderStyle: 'progressive',
        useBLA: this.settings.useBLA,
        orbitData: msg,
        juliaMode: false,
      });
    }
  }

  _requestLiveJuliaMorph() {
    if (!this.juliaMode) return;
    const now = performance.now();
    const mZoom = feToNumber(this._getZoomFE(this.mandelViewport));
    const jZoom = feToNumber(this._getZoomFE(this.juliaViewport));
    const isDirect = !this.settings.forcePerturb && mZoom < PERTURB_ZOOM_THRESHOLD && jZoom < PERTURB_ZOOM_THRESHOLD;

    if (isDirect) {
      // Smooth real-time morphing at ~30-60fps during PiP drag!
      if (now - this.pipMorphThrottle < 24) return;
      this.pipMorphThrottle = now;
      this.requestRender({ liveMorph: true });
    } else {
      // Deep arbitrary-precision Julia: throttle perturbation morphs cleanly during drag
      if (now - this.pipMorphThrottle < 220) return;
      this.pipMorphThrottle = now;
      this.requestRender({ liveMorph: true });
    }
  }

  _initPipHandlers() {
    // PiP header buttons
    document.getElementById('btn-pip-close').addEventListener('click', (e) => {
      e.stopPropagation();
      this.setFractalMode(false);
    });

    document.getElementById('btn-pip-home').addEventListener('click', (e) => {
      e.stopPropagation();
      if (!this.juliaMode) return;
      if (this.pipRenderer) this.pipRenderer.captureVisualCache(this.mandelViewport);
      this.mandelViewport = this._makeViewport('-0.5', '0', 0.0);
      this._updatePipHUD();
      this._requestPipRender();
      this.requestRender({ immediate: true });
    });

    document.getElementById('btn-pip-size').addEventListener('click', (e) => {
      e.stopPropagation();
      this.pipExpanded = !this.pipExpanded;
      this.pipEl.classList.toggle('expanded', this.pipExpanded);
      // Wait for CSS transition frame or resize immediately with target dimensions
      setTimeout(() => {
        this._resizePip();
        this._requestPipRender();
      }, 200);
    });

    // Draggable PiP window via header bar
    let winDragging = false;
    let winOffX = 0;
    let winOffY = 0;
    this.pipHeaderEl.addEventListener('pointerdown', (e) => {
      if (e.target.closest('button')) return;
      winDragging = true;
      const rect = this.pipEl.getBoundingClientRect();
      winOffX = e.clientX - rect.left;
      winOffY = e.clientY - rect.top;
      this.pipHeaderEl.setPointerCapture(e.pointerId);
    });
    this.pipHeaderEl.addEventListener('pointermove', (e) => {
      if (!winDragging) return;
      const w = this.pipEl.offsetWidth;
      const h = this.pipEl.offsetHeight;
      const x = Math.max(8, Math.min(window.innerWidth - w - 8, e.clientX - winOffX));
      const y = Math.max(8, Math.min(window.innerHeight - h - 8, e.clientY - winOffY));
      this.pipEl.style.left = `${x}px`;
      this.pipEl.style.top = `${y}px`;
      this.pipEl.style.bottom = 'auto';
    });
    this.pipHeaderEl.addEventListener('pointerup', () => {
      winDragging = false;
    });

    // Interactive navigation inside Mandelbrot PiP canvas (Pan + Wheel Zoom + DblClick)
    let pipDragging = false;
    let pipStartX = 0;
    let pipStartY = 0;
    let pipStartVp = null;

    const applyPipPan = (vp, cssDx, cssDy, snap = false) => {
      const rect = this.pipCanvas.getBoundingClientRect();
      let dxComp = (cssDx / rect.width) * this.pipRenderer.screenW;
      let dyComp = (cssDy / rect.height) * this.pipRenderer.screenH;
      if (snap) {
        dxComp = Math.round(dxComp);
        dyComp = Math.round(dyComp);
      }
      const pixStepFE = feNormalize(vp.scaleFE.m / this.pipRenderer.screenH, vp.scaleFE.e);
      vp.centerRe += bfFromFloatExp(feScale(pixStepFE, -dxComp), vp.precision);
      vp.centerIm += bfFromFloatExp(feScale(pixStepFE, dyComp), vp.precision);
    };

    const applyPipZoom = (vp, clientX, clientY, factor) => {
      const rect = this.pipCanvas.getBoundingClientRect();
      const aspect = rect.width / rect.height;
      const normX = (clientX - rect.left) / rect.width - 0.5;
      const normY = 0.5 - (clientY - rect.top) / rect.height;
      const newScaleFE = feScale(vp.scaleFE, factor);
      if (feLog10(newScaleFE) > 1.2) return;
      const shiftFactor = 1.0 - factor;
      const dReFE = feScale(vp.scaleFE, normX * aspect * shiftFactor);
      const dImFE = feScale(vp.scaleFE, normY * shiftFactor);
      vp.scaleFE = newScaleFE;
      this._ensureViewportPrecision(vp);
      vp.centerRe += bfFromFloatExp(dReFE, vp.precision);
      vp.centerIm += bfFromFloatExp(dImFE, vp.precision);
    };

    this.pipCanvas.addEventListener('pointerdown', (e) => {
      if (e.button === 2 || !this.pipRenderer) return;
      this.pipCanvas.setPointerCapture(e.pointerId);
      pipDragging = true;
      this.pipGestureActive = true;
      pipStartX = e.clientX;
      pipStartY = e.clientY;
      pipStartVp = this._cloneViewport(this.mandelViewport);
      this.pipCanvas.classList.add('dragging');
      this.pipRenderer.captureVisualCache(this.mandelViewport);
      this._cancelPipWorker();
      this.pipRenderer.pauseRender();
    });

    this.pipCanvas.addEventListener('pointermove', (e) => {
      if (!pipDragging || !this.pipRenderer) return;
      const dx = e.clientX - pipStartX;
      const dy = e.clientY - pipStartY;
      const vp = this._cloneViewport(pipStartVp);
      applyPipPan(vp, dx, dy, false);
      this.mandelViewport = vp;
      this.pipRenderer.drawCachedPreview(this.mandelViewport);
      this._updatePipHUD();
      this._requestLiveJuliaMorph();
    });

    const endPipDrag = (e) => {
      if (!pipDragging) return;
      pipDragging = false;
      this.pipGestureActive = false;
      this.pipCanvas.classList.remove('dragging');
      const dx = e.clientX - pipStartX;
      const dy = e.clientY - pipStartY;
      const vp = this._cloneViewport(pipStartVp);
      if (Math.hypot(dx, dy) > 1.5) {
        applyPipPan(vp, dx, dy, true);
        this.mandelViewport = vp;
      }
      this._updatePipHUD();
      this._requestPipRender();
      // Finalize full-quality Julia render at the exact settled parameter c
      this.requestRender({ immediate: true });
    };
    this.pipCanvas.addEventListener('pointerup', endPipDrag);
    this.pipCanvas.addEventListener('pointercancel', endPipDrag);

    this.pipCanvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!this.pipRenderer) return;
        if (!this.pipGestureActive) {
          this.pipRenderer.captureVisualCache(this.mandelViewport);
          this.pipGestureActive = true;
          this._cancelPipWorker();
          this.pipRenderer.pauseRender();
        }
        const delta = Math.max(-180, Math.min(180, e.deltaY));
        const factor = Math.pow(1.0022, delta);
        applyPipZoom(this.mandelViewport, e.clientX, e.clientY, factor);
        this.pipRenderer.drawCachedPreview(this.mandelViewport);
        this._updatePipHUD();
        this._requestLiveJuliaMorph();

        clearTimeout(this.pipWheelDebounce);
        this.pipWheelDebounce = setTimeout(() => {
          this.pipGestureActive = false;
          this._requestPipRender();
          this.requestRender({ immediate: true });
        }, 120);
      },
      { passive: false }
    );

    this.pipCanvas.addEventListener('dblclick', (e) => {
      e.preventDefault();
      if (!this.pipRenderer) return;
      this.pipRenderer.captureVisualCache(this.mandelViewport);
      applyPipZoom(this.mandelViewport, e.clientX, e.clientY, e.altKey ? 4.0 : 0.25);
      this.pipRenderer.drawCachedPreview(this.mandelViewport);
      this._updatePipHUD();
      this._requestPipRender();
      this.requestRender({ immediate: true });
    });

    this.pipCanvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      if (!this.pipRenderer) return;
      this.pipRenderer.captureVisualCache(this.mandelViewport);
      applyPipZoom(this.mandelViewport, e.clientX, e.clientY, 2.5);
      this.pipRenderer.drawCachedPreview(this.mandelViewport);
      this._updatePipHUD();
      this._requestPipRender();
      this.requestRender({ immediate: true });
    });
  }

  _getJuliaParamInfo() {
    this._ensureViewportPrecision(this.mandelViewport);
    const cReF = feToNumber(bfToFloatExp(this.mandelViewport.centerRe, this.mandelViewport.precision));
    const cImF = feToNumber(bfToFloatExp(this.mandelViewport.centerIm, this.mandelViewport.precision));
    const key = `${this.mandelViewport.centerRe.toString(16)}:${this.mandelViewport.centerIm.toString(16)}:${this.mandelViewport.precision}`;
    return { cVec: [cReF, cImF], key };
  }

  // ==========================================================================
  // Pipeline Orchestration (Direct GPU vs Arbitrary-Precision CPU+GPU Perturbation)
  // ==========================================================================
  _cancelWorker() {
    this.jobId++;
    if (this.workerBusy) {
      this.worker.postMessage({ type: 'cancel', jobId: this.jobId });
      this.workerBusy = false;
    }
  }

  requestRender({ sameViewport = false, liveMorph = false } = {}) {
    this._cancelWorker();
    this._ensureViewportPrecision(this.viewport);

    const activeZoomNum = feToNumber(this._getZoomFE(this.viewport));
    const mandelZoomNum = feToNumber(this._getZoomFE(this.mandelViewport));
    const needsPerturb =
      this.settings.forcePerturb ||
      activeZoomNum >= PERTURB_ZOOM_THRESHOLD ||
      (this.juliaMode && mandelZoomNum >= PERTURB_ZOOM_THRESHOLD);

    const effectiveIter = liveMorph ? Math.min(this.settings.maxIter, 600) : this.settings.maxIter;
    const effectiveAA = liveMorph ? 1 : this.settings.aaSamples;
    const effectiveStyle = liveMorph ? 'progressive' : this.settings.renderStyle;
    const juliaInfo = this.juliaMode ? this._getJuliaParamInfo() : { cVec: [0, 0], key: '' };

    if (!needsPerturb) {
      this.lastRenderMode = 'direct';
      this.lastOrbitInfo = null;
      this.renderer.startRender({
        viewport: this.viewport,
        mode: 'direct',
        maxIter: effectiveIter,
        aaSamples: effectiveAA,
        renderStyle: effectiveStyle,
        useBLA: false,
        sameRefOrbit: sameViewport,
        juliaMode: this.juliaMode,
        juliaC: juliaInfo.cVec,
        juliaKey: juliaInfo.key,
      });
      this._updateHUD();
      this._updateTelemetry();
      return;
    }

    // Perturbation Mode: dispatch arbitrary-precision reference orbit + BLA to CPU worker!
    this.lastRenderMode = 'perturbation';
    this.workerBusy = true;
    const myJobId = ++this.jobId;
    this._pendingLiveMorph = liveMorph;
    this._pendingJuliaKey = juliaInfo.key;

    const aspect = this.canvas.width / this.canvas.height;
    const halfDiagFactor = 0.5 * Math.hypot(aspect, 1.0);
    const boxRadiusFE = feScale(this.viewport.scaleFE, halfDiagFactor);

    this.renderer.pauseRender();
    if (!liveMorph) {
      this.renderer.drawCachedPreview(this.viewport);
    }
    this._updateHUD('CPU Orbit…');

    if (this.juliaMode) {
      this._ensureViewportPrecision(this.mandelViewport);
      this.worker.postMessage({
        type: 'compute',
        jobId: myJobId,
        juliaMode: true,
        centerRe: this.mandelViewport.centerRe,
        centerIm: this.mandelViewport.centerIm,
        precision: this.mandelViewport.precision,
        juliaCenterRe: this.juliaViewport.centerRe,
        juliaCenterIm: this.juliaViewport.centerIm,
        juliaPrecision: this.juliaViewport.precision,
        useOriginRef: activeZoomNum < PERTURB_ZOOM_THRESHOLD,
        maxIter: effectiveIter,
        maxRefLen: this.renderer.maxRefLen,
        boxRadiusFE,
        useNewton: false,
        useBLA: this.settings.useBLA,
      });
    } else {
      this.worker.postMessage({
        type: 'compute',
        jobId: myJobId,
        juliaMode: false,
        centerRe: this.viewport.centerRe,
        centerIm: this.viewport.centerIm,
        precision: this.viewport.precision,
        maxIter: effectiveIter,
        maxRefLen: this.renderer.maxRefLen,
        boxRadiusFE,
        useNewton: this.settings.useNewton,
        useBLA: this.settings.useBLA,
      });
    }
  }

  _onWorkerMessage(msg) {
    if (msg.jobId !== this.jobId) return; // Stale job cancelled by newer pan/zoom

    if (msg.type === 'progress') {
      const pct = Math.round((msg.done / Math.max(1, msg.total)) * 100);
      this._updateHUD(`Orbit ${pct}%`);
      this.hudProgressFill.style.width = `${Math.min(15, Math.round(pct * 0.15))}%`;
      return;
    }

    if (msg.type === 'result') {
      this.workerBusy = false;
      this.lastOrbitInfo = msg;
      const liveMorph = Boolean(this._pendingLiveMorph);

      this.renderer.startRender({
        viewport: this.viewport,
        mode: 'perturbation',
        maxIter: liveMorph ? Math.min(this.settings.maxIter, 600) : this.settings.maxIter,
        aaSamples: liveMorph ? 1 : this.settings.aaSamples,
        renderStyle: liveMorph ? 'progressive' : this.settings.renderStyle,
        useBLA: this.settings.useBLA,
        orbitData: msg,
        sameRefOrbit: false,
        juliaMode: this.juliaMode,
        juliaKey: this._pendingJuliaKey || '',
      });

      this._updateHUD();
      this._updateTelemetry();
    }
  }

  // ==========================================================================
  // Animation Loop (Progressive GPU Stepping + PiP Stepping + Live Palette Cycling)
  // ==========================================================================
  _loop(now) {
    const dt = Math.min(0.05, (now - this._lastFrameTime) / 1000);
    this._lastFrameTime = now;

    let needDisplay = false;

    if (this.settings.cycleGrad) {
      const next = (this.renderer.shaderParams.gradOffset + dt * 0.08) % 1.0;
      this.renderer.shaderParams.gradOffset = next;
      this.gradOffsetEl.value = next.toFixed(3);
      this.gradOffsetVal.textContent = next.toFixed(2);
      needDisplay = true;
      if (this.pipRenderer && this.juliaMode) {
        this.pipRenderer.shaderParams.gradOffset = next;
      }
    }

    if (this.renderer.isRendering && !this.isGestureActive) {
      const stillRunning = this.renderer.stepFrame(11);
      this._updateHUD();
      if (!stillRunning) {
        this._updateTelemetry();
      }
    } else if (needDisplay && !this.isGestureActive) {
      this.renderer.display();
    }

    // Step lightweight Mandelbrot PiP renderer with a small 3ms budget so it stays snappy without slowing main Julia
    if (this.juliaMode && this.pipRenderer && !this.pipGestureActive) {
      if (this.pipRenderer.isRendering) {
        this.pipRenderer.stepFrame(3);
      } else if (needDisplay) {
        this.pipRenderer.display();
      }
    }

    requestAnimationFrame((t) => this._loop(t));
  }

  _updateHUD(overridePassLabel = null) {
    this.hudZoom.textContent = formatZoom(this._getZoomFE());
    this.hudIters.textContent = this.settings.maxIter.toLocaleString();

    if (overridePassLabel) {
      this.hudPass.textContent = overridePassLabel;
      this.hudBadge.textContent = 'CPU Orbit';
      this.hudBadge.className = 'badge badge-cpu';
      if (overridePassLabel === 'CPU Orbit…') {
        this.hudProgressFill.style.width = '2%';
      }
      return;
    }

    const st = this.renderer.stats;
    // Map perturbation GPU progress into 15..100% so CPU Orbit (0..15%) -> GPU is strictly monotonic
    const displayPct =
      this.lastRenderMode === 'perturbation' && st.progressPct < 100
        ? Math.min(99, Math.round(15 + st.progressPct * 0.85))
        : st.progressPct;
    if (this.isGestureActive) {
      this.hudPass.textContent = 'Cached 60fps';
    } else {
      this.hudPass.textContent = this.renderer.isRendering
        ? `${st.tierLabel} · ${displayPct}%`
        : `${st.tierLabel} ✓`;
    }
    this.hudProgressFill.style.width = `${this.isGestureActive ? 100 : displayPct}%`;

    if (this.lastRenderMode === 'perturbation') {
      const f32Tag = this.renderer.perturbFastMode ? ' F32' : '';
      const blaTag = this.settings.useBLA ? ' + BLA' : '';
      this.hudBadge.textContent = `Perturb${f32Tag}${blaTag}`;
      this.hudBadge.className = 'badge badge-perturb';
    } else {
      this.hudBadge.textContent = 'GPU Direct';
      this.hudBadge.className = 'badge badge-direct';
    }
  }

  _updateTelemetry() {
    this.telePrec.textContent = `${this.viewport.precision}-bit`;
    this.teleCache.textContent = `${this.renderer.stats.reusedPct}%`;
    this.teleGpuMs.textContent =
      this.renderer.stats.lastRenderMs > 0 && !this.renderer.isRendering
        ? `${this.renderer.stats.lastRenderMs.toFixed(1)} ms`
        : 'Rendering…';

    if (this.lastRenderMode === 'direct' || !this.lastOrbitInfo) {
      this.teleEngine.textContent = 'Direct Float32 GPU';
      this.teleOrbit.textContent = 'Not needed';
      this.telePeriod.textContent = '—';
      this.teleBla.textContent = '—';
      this.teleCpuMs.textContent = '0 ms';
    } else {
      const info = this.lastOrbitInfo;
      this.teleEngine.textContent = this.renderer.stats.engineDetail || 'Perturb + Zhuoran';
      this.teleOrbit.textContent = `${info.refLen.toLocaleString()} pts`;
      this.telePeriod.textContent =
        info.foundPeriod > 0 ? `p = ${info.foundPeriod}` : 'Center ref';
      this.teleBla.textContent =
        this.settings.useBLA && info.blaMaxLevel > 0
          ? `${info.blaValidNodes.toLocaleString()} (≤2^${info.blaMaxLevel})`
          : 'Off';
      this.teleCpuMs.textContent = `${info.timings.totalMs.toFixed(1)} ms`;
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  try {
    window.fractalApp = new FractalExplorerApp();
  } catch (err) {
    document.body.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:center;height:100vh;padding:24px;text-align:center;color:#e2e8f0;background:#07090f;font-family:sans-serif;">
        <div style="max-width:460px;">
          <h2 style="margin-bottom:10px;">WebGL2 Initialization Error</h2>
          <p style="color:#94a3b8;line-height:1.5;">${err.message}</p>
        </div>
      </div>
    `;
  }
});
