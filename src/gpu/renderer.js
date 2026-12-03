// WebGL2 Multi-Pass Progressive Bayer Renderer
// Features:
// - 8x8 Bayer sub-grid atlas (even spatial distribution: 8x8 -> 4x4 -> 2x2 -> 1x1 -> SSAA)
// - Paired ping-pong MRT state textures so canonical buffer 0 is always up-to-date
// - Time-budgeted iteration wavefronts so pixels render live as they reach divergence
// - Asynchronous WebGL2 occlusion queries for zero-stall tier convergence detection
// - Viewport caching: instant 60fps reprojected pan/zoom + pixel-exact pan reuse
// - Real-time 60fps shader / gradient / 3D relief updates without recomputing fractal iterations

import {
  FULLSCREEN_VS,
  DIRECT_COMPUTE_FS,
  PERTURB_COMPUTE_FS,
  REPROJECT_CACHE_FS,
  DISPLAY_FS,
  CACHE_BLIT_FS,
  ACTIVE_CHECK_FS,
  UNPACK_AA_LAYER_FS,
} from './shaders.js';

import { feToNumber, feDiv, feNormalize, feLog10, feFromNumber } from '../math/floatexp.js';
import { bfRescale, bfToFloatExp } from '../math/bigfixed.js';

const ORBIT_TEX_W = 4096;
const BLA_TEX_W = 4096; // 2048 BLA nodes per row (2 RGBA32F texels per node)

// Construct exact 8x8 Bayer ordered tile list grouped into 4 progressive density tiers
function buildBayerTiers() {
  // Standard 8x8 Bayer matrix values 0..63
  const bayer8 = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
  ];

  const tier0 = []; // (ox%8==0 && oy%8==0) -> 1 tile (8x8 stride)
  const tier1 = []; // (ox%4==0 && oy%4==0) -> 3 tiles (4x4 stride)
  const tier2 = []; // (ox%2==0 && oy%2==0) -> 12 tiles (2x2 stride)
  const tier3 = []; // remaining 48 tiles (1x1 stride)

  for (let oy = 0; oy < 8; oy++) {
    for (let ox = 0; ox < 8; ox++) {
      const entry = { ox, oy, order: bayer8[oy][ox] };
      if ((ox & 7) === 0 && (oy & 7) === 0) tier0.push(entry);
      else if ((ox & 3) === 0 && (oy & 3) === 0) tier1.push(entry);
      else if ((ox & 1) === 0 && (oy & 1) === 0) tier2.push(entry);
      else tier3.push(entry);
    }
  }

  const cmp = (a, b) => a.order - b.order;
  tier0.sort(cmp);
  tier1.sort(cmp);
  tier2.sort(cmp);
  tier3.sort(cmp);

  return [
    { name: '8×8', stride: 8, tiles: tier0 },
    { name: '4×4', stride: 4, tiles: tier1 },
    { name: '2×2', stride: 2, tiles: tier2 },
    { name: '1×1', stride: 1, tiles: tier3 },
  ];
}

const BAYER_TIERS = buildBayerTiers();

// Subpixel jitter patterns for SSAA (sample 0 is always (0, 0) = native 1x1 pass)
const AA_OFFSETS = {
  1: [[0, 0]],
  4: [
    [0, 0],
    [0.375, -0.125],
    [-0.125, -0.375],
    [-0.375, 0.125],
  ],
  16: [
    [0, 0],
    [-0.375, -0.375], [0.125, -0.375], [-0.125, -0.125],
    [0.375, -0.125], [-0.375, 0.125], [0.125, 0.125],
    [-0.125, 0.375], [0.375, 0.375], [-0.25, -0.25],
    [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25],
    [0.0, -0.375], [-0.375, 0.0], [0.375, 0.0],
  ],
};

function compileShader(gl, type, source) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${log}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${log}`);
  }
  return prog;
}

function getUniforms(gl, prog, names) {
  const u = {};
  for (const name of names) {
    u[name] = gl.getUniformLocation(prog, name);
  }
  return u;
}

export class FractalRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is required for this fractal explorer.');
    }
    this.gl = gl;

    const extFloat = gl.getExtension('EXT_color_buffer_float');
    if (!extFloat) {
      throw new Error('WebGL2 EXT_color_buffer_float extension is not supported on this GPU.');
    }
    this.hasFloatLinear = Boolean(gl.getExtension('OES_texture_float_linear'));
    // Safe upper bound on reference orbit / BLA table length based on hardware MAX_TEXTURE_SIZE.
    // With BLA_TEX_W = 4096 (2048 BLA nodes/row), even 4096-max GPUs support ~8.38M points,
    // and desktop 16384-max GPUs easily cover the full 10,000,000 iteration cap without premature rebasing!
    this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    this.maxRefLen = Math.min(10000000, this.maxTexSize * 2048 - 2048);

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this._initPrograms();
    this._initStaticTextures();

    // Dynamic compute buffers
    this.screenW = 0;
    this.screenH = 0;
    this.tileW = 0;
    this.tileH = 0;
    this.atlasW = 0;
    this.atlasH = 0;
    this.buffers = null; // [buf0, buf1] for compute ping-pong
    this.prevBuffers = null; // Snapshot of atlas for pan pixel-reuse
    this.cacheTargets = null; // Double-buffered [cache0, cache1] to prevent WebGL2 feedback loops
    this.cacheReadIdx = 0;
    this.cacheW = 0;
    this.cacheH = 0;
    this.aaSamplesTex = null; // R32F TEXTURE_2D_ARRAY storing raw smoothIter per SSAA sample
    this.aaLayerFbo = null;
    this.aaAllocatedLayers = 0;
    this.aaAllocatedW = 0;
    this.aaAllocatedH = 0;
    this.aaSamplesCompleted = 0;

    // Occlusion query for asynchronous zero-stall tier completion detection
    this.activeQuery = gl.createQuery();
    this.queryInFlight = false;
    this.queryTier = -1;
    this.queryGen = -1;

    // Non-blocking GPU fence sync for adaptive ~10ms frame pacing (zero UI/navigation lag!)
    this.frameFence = null;
    this.fenceSubmitTime = 0;
    this.gpuWorkBudget = 1536;
    this.lastGpuFrameMs = 8;

    // Render state
    this.renderGen = 0;
    this.mode = 'direct'; // 'direct' | 'perturbation'
    this.viewport = null; // { centerRe, centerIm, scaleFE, precision }
    this.atlasViewport = null; // Viewport corresponding to current buffers[0]
    this.cacheViewport = null; // Viewport corresponding to visual cacheTargets[cacheReadIdx]
    this.hasRenderedAnyFrame = false;
    this.orbitData = null; // Perturbation reference orbit + BLA metadata

    // Progressive tier scheduler state
    this.isRendering = false;
    this.currentTier = 0;
    this.tierStepsDone = [0, 0, 0, 0];
    this.tierTileCursor = 0;
    this.tierWaveBatch = 128;
    this.currentAASample = 0;
    this.aaTargetSamples = 1;
    this.maxIter = 1000;
    this.useBLA = true;

    // Shader / aesthetic uniforms
    this.shaderParams = {
      gradScale: 1.0,
      gradOffset: 0.0,
      colorCurve: 0, // 0=Log, 1=Sqrt, 2=Linear
      wrapMode: 0,   // 0=Cyclic, 1=Mirror
      relief: 0.25,
      reliefRadius: 1.25,
      lightAngle: 0.75,
      interiorColor: [0.02, 0.02, 0.035],
    };

    // Telemetry
    this.stats = {
      tierLabel: 'Idle',
      progressPct: 0,
      reusedPct: 0,
      renderStartMs: 0,
      lastRenderMs: 0,
      framesRendered: 0,
    };
  }

  _initPrograms() {
    const gl = this.gl;

    this.progDirect = createProgram(gl, FULLSCREEN_VS, DIRECT_COMPUTE_FS);
    this.uDirect = getUniforms(gl, this.progDirect, [
      'uStateA', 'uStateB', 'uResult',
      'uScreenSize', 'uTileSize', 'uCenter', 'uPixelStep', 'uJitter',
      'uMaxIter', 'uBatchIters',
    ]);

    this.progPerturb = createProgram(gl, FULLSCREEN_VS, PERTURB_COMPUTE_FS);
    this.uPerturb = getUniforms(gl, this.progPerturb, [
      'uStateA', 'uStateB', 'uResult',
      'uOrbitTex', 'uBlaTex', 'uRefLen', 'uUseBLA', 'uBlaMaxLevel',
      'uBlaOffsets', 'uBlaCounts',
      'uScreenSize', 'uTileSize',
      'uOffReM', 'uOffReE', 'uOffImM', 'uOffImE',
      'uPixelStepM', 'uPixelStepE', 'uJitter',
      'uMaxIter', 'uBatchIters',
    ]);

    this.progReproject = createProgram(gl, FULLSCREEN_VS, REPROJECT_CACHE_FS);
    this.uReproject = getUniforms(gl, this.progReproject, [
      'uPrevStateA', 'uPrevStateB', 'uPrevResult',
      'uScreenSize', 'uTileSize', 'uPrevScreenSize', 'uPrevTileSize',
      'uPixelShift', 'uKeepState',
    ]);

    this.progDisplay = createProgram(gl, FULLSCREEN_VS, DISPLAY_FS);
    this.uDisplay = getUniforms(gl, this.progDisplay, [
      'uResultTex', 'uStateBTex', 'uGradientTex', 'uCacheTex', 'uAaSamplesTex',
      'uScreenSize', 'uTileSize', 'uCanvasSize',
      'uHasCache', 'uCacheOffset', 'uCacheScale',
      'uAaSampleCount', 'uGradScale', 'uGradOffset', 'uColorCurve', 'uWrapMode',
      'uRelief', 'uReliefRadius', 'uZoomLog10', 'uLightAngle', 'uInteriorColor',
    ]);

    this.progCacheBlit = createProgram(gl, FULLSCREEN_VS, CACHE_BLIT_FS);
    this.uCacheBlit = getUniforms(gl, this.progCacheBlit, [
      'uTex', 'uCanvasSize', 'uOffset', 'uScale', 'uBgColor',
    ]);

    this.progActiveCheck = createProgram(gl, FULLSCREEN_VS, ACTIVE_CHECK_FS);
    this.uActiveCheck = getUniforms(gl, this.progActiveCheck, ['uStateBTex']);

    this.progUnpackAA = createProgram(gl, FULLSCREEN_VS, UNPACK_AA_LAYER_FS);
    this.uUnpackAA = getUniforms(gl, this.progUnpackAA, [
      'uResultTex', 'uStateBTex', 'uScreenSize', 'uTileSize',
    ]);
  }

  _initStaticTextures() {
    const gl = this.gl;

    // 512x1 RGBA8 gradient LUT texture
    this.gradientTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.gradientTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    // Reference orbit texture (RGBA32F storing FloatExp2 [xm, ym, exp, 0])
    this.orbitTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.orbitTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array([0, 0, -1000000, 0]));

    // BLA binary tree texture (RGBA32F)
    this.blaTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.blaTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 2, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(8));

    // Tiny dummy 1x1x1 R32F 2D array texture so TEXTURE4 always has a valid sampler2DArray bound
    this.dummyAaArrayTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.dummyAaArrayTex);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R32F, 1, 1, 1);
  }

  _ensureAaSamplesArray(layers) {
    const gl = this.gl;
    if (
      this.aaSamplesTex &&
      this.aaAllocatedLayers === layers &&
      this.aaAllocatedW === this.screenW &&
      this.aaAllocatedH === this.screenH
    ) {
      return;
    }
    if (this.aaSamplesTex) {
      gl.deleteTexture(this.aaSamplesTex);
      this.aaSamplesTex = null;
    }
    if (!this.aaLayerFbo) {
      this.aaLayerFbo = gl.createFramebuffer();
    }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.R32F, this.screenW, this.screenH, layers);
    this.aaSamplesTex = tex;
    this.aaAllocatedLayers = layers;
    this.aaAllocatedW = this.screenW;
    this.aaAllocatedH = this.screenH;
  }

  _createComputeTarget(w, h) {
    const gl = this.gl;
    const makeTex = (internalFormat, format, type) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, null);
      return tex;
    };

    const stateA = makeTex(gl.RGBA32F, gl.RGBA, gl.FLOAT);
    const stateB = makeTex(gl.RGBA32I, gl.RGBA_INTEGER, gl.INT);
    const result = makeTex(gl.RGBA32F, gl.RGBA, gl.FLOAT);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, stateA, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, stateB, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, result, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    return { stateA, stateB, result, fbo, w, h };
  }

  _destroyComputeTarget(t) {
    if (!t) return;
    const gl = this.gl;
    gl.deleteTexture(t.stateA);
    gl.deleteTexture(t.stateB);
    gl.deleteTexture(t.result);
    gl.deleteFramebuffer(t.fbo);
  }

  _createColorTarget(w, h, useHalfFloat = false) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (useHalfFloat) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo, w, h };
  }

  _destroyColorTarget(t) {
    if (!t) return;
    const gl = this.gl;
    gl.deleteTexture(t.tex);
    gl.deleteFramebuffer(t.fbo);
  }

  resize(cssWidth, cssHeight, resolutionScale = 1.0) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const canvasW = Math.max(64, Math.round(cssWidth * dpr));
    const canvasH = Math.max(64, Math.round(cssHeight * dpr));

    if (this.canvas.width !== canvasW || this.canvas.height !== canvasH) {
      this.canvas.width = canvasW;
      this.canvas.height = canvasH;
    }

    const screenW = Math.max(64, Math.round(cssWidth * resolutionScale));
    const screenH = Math.max(64, Math.round(cssHeight * resolutionScale));

    if (screenW === this.screenW && screenH === this.screenH && this.buffers) {
      return false;
    }

    // Preserve visual snapshot before resizing compute buffers
    if (this.buffers && this.atlasViewport) {
      this.captureVisualCache(this.atlasViewport);
    }

    this.screenW = screenW;
    this.screenH = screenH;
    this.tileW = Math.ceil(screenW / 8);
    this.tileH = Math.ceil(screenH / 8);
    this.atlasW = this.tileW * 8;
    this.atlasH = this.tileH * 8;

    if (this.buffers) {
      this._destroyComputeTarget(this.buffers[0]);
      this._destroyComputeTarget(this.buffers[1]);
    }
    if (this.prevBuffers) {
      this._destroyComputeTarget(this.prevBuffers);
    }
    if (this.aaSamplesTex) {
      this.gl.deleteTexture(this.aaSamplesTex);
      this.aaSamplesTex = null;
      this.aaAllocatedLayers = 0;
    }

    this.buffers = [
      this._createComputeTarget(this.atlasW, this.atlasH),
      this._createComputeTarget(this.atlasW, this.atlasH),
    ];
    this.prevBuffers = this._createComputeTarget(this.atlasW, this.atlasH);

    this._clearComputeTarget(this.buffers[0]);
    this._clearComputeTarget(this.buffers[1]);
    this.atlasViewport = null;
    this.aaSamplesCompleted = 0;

    return true;
  }

  _clearComputeTarget(target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, target.w, target.h);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferiv(gl.COLOR, 1, [-1000000, 0, 0, 0]); // status = 0 (UNINITIALIZED)
    gl.clearBufferfv(gl.COLOR, 2, [0, 0, 0, 0]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  /**
   * Upload 512x1 RGBA8 gradient lookup texture from GradientEditor.
   */
  updateGradientTexture(rgbaUint8Array) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.gradientTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      rgbaUint8Array.length / 4,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      rgbaUint8Array
    );
  }

  setShaderParams(params) {
    Object.assign(this.shaderParams, params);
    // Raw R32F SSAA sample layers stay intact in aaSamplesTex, so shader/gradient/lighting
    // edits re-shade all completed anti-aliasing samples live at 60fps without re-rendering!
  }

  /**
   * Upload arbitrary-precision reference orbit & BLA tree produced by CPU worker.
   */
  uploadOrbitAndBLA(data) {
    const gl = this.gl;
    this.orbitData = data;

    // Upload Z_0..Z_refLen as FloatExp2 quads into RGBA32F texture (width 2048)
    const count = data.refLen + 1;
    const rows = Math.max(1, Math.ceil(count / ORBIT_TEX_W));
    const paddedOrbit = new Float32Array(ORBIT_TEX_W * rows * 4);
    paddedOrbit.set(data.orbit.subarray(0, count * 4));

    gl.bindTexture(gl.TEXTURE_2D, this.orbitTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      ORBIT_TEX_W,
      rows,
      0,
      gl.RGBA,
      gl.FLOAT,
      paddedOrbit
    );

    // Upload BLA tree into RGBA32F texture (width 4096 = 2048 nodes/row)
    const nodeCount = Math.max(1, data.blaNodeCount);
    const blaRows = Math.max(1, Math.ceil(nodeCount / 2048));
    const paddedBla = new Float32Array(BLA_TEX_W * blaRows * 4);
    paddedBla.set(data.blaData.subarray(0, Math.min(data.blaData.length, paddedBla.length)));

    gl.bindTexture(gl.TEXTURE_2D, this.blaTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      BLA_TEX_W,
      blaRows,
      0,
      gl.RGBA,
      gl.FLOAT,
      paddedBla
    );
  }

  /**
   * Snapshot the currently rendered image into double-buffered cacheTargets so subsequent
   * pans & zooms have an instant, smooth 60fps visual backdrop with zero feedback loop or blanking.
   */
  captureVisualCache(viewport) {
    if (!viewport || !this.buffers) return;
    // If the current atlas hasn't rendered any pixels for this viewport yet (e.g. rapid wheel
    // scroll while CPU orbit is computing), preserve the existing aligned cache snapshot!
    if (!this.hasRenderedAnyFrame && this.cacheViewport && this.cacheTargets) {
      return;
    }

    const gl = this.gl;

    if (!this.cacheTargets || this.cacheW !== this.canvas.width || this.cacheH !== this.canvas.height) {
      if (this.cacheTargets) {
        this._destroyColorTarget(this.cacheTargets[0]);
        this._destroyColorTarget(this.cacheTargets[1]);
      }
      this.cacheTargets = [
        this._createColorTarget(this.canvas.width, this.canvas.height, false),
        this._createColorTarget(this.canvas.width, this.canvas.height, false),
      ];
      this.cacheReadIdx = 0;
      this.cacheW = this.canvas.width;
      this.cacheH = this.canvas.height;
      this.cacheViewport = null;
    }

    const writeIdx = 1 - this.cacheReadIdx;
    const dst = this.cacheTargets[writeIdx];

    // Render current Display Shader output into dst.fbo while reading any prior cache
    // from cacheTargets[cacheReadIdx] (never the same texture -> zero WebGL2 feedback loop!).
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, this.cacheW, this.cacheH);
    this._drawDisplayInternal(viewport);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.cacheReadIdx = writeIdx;
    this.cacheViewport = {
      centerRe: viewport.centerRe,
      centerIm: viewport.centerIm,
      scaleFE: { m: viewport.scaleFE.m, e: viewport.scaleFE.e },
      precision: viewport.precision,
      aspect: this.canvas.width / this.canvas.height,
    };
  }

  /**
   * Compute relative UV transform (cacheUV = screenUV * scale + offset) between
   * `currentVp` and `this.cacheViewport` in exact arbitrary precision (works at 10^500 zoom!).
   */
  _computeCacheTransform(currentVp) {
    if (!this.cacheViewport || !currentVp) {
      return { hasCache: false, scale: 1, offX: 0, offY: 0 };
    }
    const cv = this.cacheViewport;
    // ratio = currentScale / cacheScale
    const ratioFE = feDiv(currentVp.scaleFE, cv.scaleFE);
    const ratio = feToNumber(ratioFE);
    if (!Number.isFinite(ratio) || ratio <= 0 || ratio > 256 || ratio < 1 / 256) {
      return { hasCache: false, scale: 1, offX: 0, offY: 0 };
    }

    // Center delta in common precision
    const P = Math.max(currentVp.precision, cv.precision);
    const curRe = bfRescale(currentVp.centerRe, currentVp.precision, P);
    const curIm = bfRescale(currentVp.centerIm, currentVp.precision, P);
    const oldRe = bfRescale(cv.centerRe, cv.precision, P);
    const oldIm = bfRescale(cv.centerIm, cv.precision, P);

    const dReFE = bfToFloatExp(curRe - oldRe, P);
    const dImFE = bfToFloatExp(curIm - oldIm, P);

    // Cache height in complex plane = cv.scaleFE, width = cv.scaleFE * aspect
    const aspect = this.canvas.width / this.canvas.height;
    const dyNorm = feToNumber(feDiv(dImFE, cv.scaleFE));
    const dxNorm = feToNumber(feDiv(dReFE, cv.scaleFE)) / aspect;

    // For screenUV in [0, 1], screen center is (0.5, 0.5):
    // cacheUV = (screenUV - 0.5) * ratio + 0.5 + (dxNorm, dyNorm)
    //         = screenUV * ratio + (0.5 * (1 - ratio) + dxNorm, 0.5 * (1 - ratio) + dyNorm)
    const offX = 0.5 * (1 - ratio) + dxNorm;
    const offY = 0.5 * (1 - ratio) + dyNorm;

    if (!Number.isFinite(offX) || !Number.isFinite(offY)) {
      return { hasCache: false, scale: 1, offX: 0, offY: 0 };
    }

    return { hasCache: true, scale: ratio, offX, offY };
  }

  /**
   * Instant 60fps preview draw during active pointer-drag or wheel-zoom gestures,
   * using ONLY the cached viewport texture (zero fractal recomputation while dragging!).
   */
  drawCachedPreview(liveViewport) {
    const gl = this.gl;
    const xform = this._computeCacheTransform(liveViewport);
    const cacheTex = this.cacheTargets ? this.cacheTargets[this.cacheReadIdx].tex : null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);

    if (!xform.hasCache || !cacheTex) {
      const bg = this.shaderParams.interiorColor;
      gl.clearColor(bg[0], bg[1], bg[2], 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return;
    }

    gl.useProgram(this.progCacheBlit);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, cacheTex);
    gl.uniform1i(this.uCacheBlit.uTex, 0);
    gl.uniform2f(this.uCacheBlit.uCanvasSize, this.canvas.width, this.canvas.height);
    gl.uniform2f(this.uCacheBlit.uOffset, xform.offX, xform.offY);
    gl.uniform1f(this.uCacheBlit.uScale, xform.scale);
    const bg = this.shaderParams.interiorColor;
    gl.uniform3f(this.uCacheBlit.uBgColor, bg[0] * 0.85 + 0.02, bg[1] * 0.85 + 0.025, bg[2] * 0.85 + 0.04);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /**
   * Begin a new progressive render for `viewport`!
   * Automatically reuses cached DONE pixels on pure pans (via GPU reprojection pass)
   * and resumes MAXED pixels when only maxIter increased!
   */
  startRender({ viewport, mode, maxIter, aaSamples, useBLA, orbitData, sameRefOrbit = false }) {
    const gl = this.gl;
    this.renderGen++;
    this.queryInFlight = false;
    if (this.frameFence) {
      gl.deleteSync(this.frameFence);
      this.frameFence = null;
    }
    this.mode = mode;
    this.maxIter = maxIter;
    this.aaTargetSamples = aaSamples || 1;
    this.useBLA = useBLA;
    this.currentAASample = 0;
    this.aaSamplesCompleted = 0;
    this.hasRenderedAnyFrame = false;
    // Start with a snappy, UI-friendly per-frame GPU work budget; closed-loop fence pacer adapts automatically
    this.gpuWorkBudget = mode === 'direct' ? 2048 : 384;

    if (orbitData) {
      this.uploadOrbitAndBLA(orbitData);
    }

    // Attempt exact pixel reuse from previous atlas if scale is unchanged (pure pan or maxIter increase!)
    let reusedPct = 0;
    let canReuse = false;
    let shiftX = 0;
    let shiftY = 0;
    let keepState = false;

    if (this.atlasViewport && this.buffers) {
      const prevVp = this.atlasViewport;
      const ratioFE = feDiv(viewport.scaleFE, prevVp.scaleFE);
      const ratio = feToNumber(ratioFE);
      if (Math.abs(ratio - 1.0) < 1e-6) {
        // Same zoom scale! Compute exact pixel shift in arbitrary precision
        const P = Math.max(viewport.precision, prevVp.precision);
        const curRe = bfRescale(viewport.centerRe, viewport.precision, P);
        const curIm = bfRescale(viewport.centerIm, viewport.precision, P);
        const oldRe = bfRescale(prevVp.centerRe, prevVp.precision, P);
        const oldIm = bfRescale(prevVp.centerIm, prevVp.precision, P);

        const dReFE = bfToFloatExp(curRe - oldRe, P);
        const dImFE = bfToFloatExp(curIm - oldIm, P);

        // pixelStep = scale / screenH
        const pixStepFE = feNormalize(viewport.scaleFE.m / this.screenH, viewport.scaleFE.e);
        const dxPix = feToNumber(feDiv(dReFE, pixStepFE));
        const dyPix = feToNumber(feDiv(dImFE, pixStepFE));

        if (
          Number.isFinite(dxPix) &&
          Number.isFinite(dyPix) &&
          Math.abs(dxPix - Math.round(dxPix)) < 0.08 &&
          Math.abs(dyPix - Math.round(dyPix)) < 0.08 &&
          Math.abs(dxPix) < this.screenW &&
          Math.abs(dyPix) < this.screenH
        ) {
          shiftX = Math.round(dxPix);
          shiftY = Math.round(dyPix);
          canReuse = true;
          keepState = (shiftX === 0 && shiftY === 0 && sameRefOrbit);
          const overlapW = Math.max(0, this.screenW - Math.abs(shiftX));
          const overlapH = Math.max(0, this.screenH - Math.abs(shiftY));
          reusedPct = Math.round(((overlapW * overlapH) / (this.screenW * this.screenH)) * 100);
        }
      }
    }

    if (canReuse) {
      // Swap buffers[0] into prevBuffers, then reproject into buffers[0]
      const tmp = this.prevBuffers;
      this.prevBuffers = this.buffers[0];
      this.buffers[0] = tmp;

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.buffers[0].fbo);
      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, this.atlasW, this.atlasH);
      gl.useProgram(this.progReproject);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.prevBuffers.stateA);
      gl.uniform1i(this.uReproject.uPrevStateA, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.prevBuffers.stateB);
      gl.uniform1i(this.uReproject.uPrevStateB, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.prevBuffers.result);
      gl.uniform1i(this.uReproject.uPrevResult, 2);

      gl.uniform2i(this.uReproject.uScreenSize, this.screenW, this.screenH);
      gl.uniform2i(this.uReproject.uTileSize, this.tileW, this.tileH);
      gl.uniform2i(this.uReproject.uPrevScreenSize, this.screenW, this.screenH);
      gl.uniform2i(this.uReproject.uPrevTileSize, this.tileW, this.tileH);
      gl.uniform2i(this.uReproject.uPixelShift, shiftX, shiftY);
      gl.uniform1i(this.uReproject.uKeepState, keepState ? 1 : 0);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    } else {
      this._clearComputeTarget(this.buffers[0]);
    }

    this.viewport = {
      centerRe: viewport.centerRe,
      centerIm: viewport.centerIm,
      scaleFE: { m: viewport.scaleFE.m, e: viewport.scaleFE.e },
      precision: viewport.precision,
    };
    this.atlasViewport = this.viewport;

    this.isRendering = true;
    this.currentTier = 0;
    this.tierStepsDone = [0, 0, 0, 0];
    this.tierTileCursor = 0;
    this.tierWaveBatch = mode === 'direct' ? 256 : 128;
    this.activeWaveHalfBatch = 0;

    this.stats.reusedPct = reusedPct;
    this.stats.renderStartMs = performance.now();
    this.stats.tierLabel = BAYER_TIERS[0].name;
    this.stats.progressPct = 0;
  }

  pauseRender() {
    this.isRendering = false;
    if (this.frameFence) {
      this.gl.deleteSync(this.frameFence);
      this.frameFence = null;
    }
  }

  /**
   * Advance progressive rendering with closed-loop GPU fence pacing (~10ms target GPU slice)
   * so the browser compositor, UI controls, and pan/zoom navigation stay locked at 60fps
   * even during the final high-iteration 1x1 and SSAA stages!
   */
  stepFrame(cpuBudgetMs = 8) {
    if (!this.isRendering || !this.viewport || !this.buffers) {
      return false;
    }

    const gl = this.gl;

    // Non-blocking GPU fence check: never pile up multiple heavy frames in the GPU command queue!
    if (this.frameFence) {
      const status = gl.clientWaitSync(this.frameFence, 0, 0);
      if (status === gl.TIMEOUT_EXPIRED) {
        // GPU is still finishing the previous slice; yield immediately so UI & input stay instant!
        return true;
      }
      gl.deleteSync(this.frameFence);
      this.frameFence = null;

      const actualGpuMs = Math.max(1.0, performance.now() - this.fenceSubmitTime);
      this.lastGpuFrameMs = actualGpuMs;

      // Adapt work budget (tile * steps per frame) to keep real GPU execution time <= ~10ms
      const targetGpuMs = 10.0;
      const ratio = Math.max(0.4, Math.min(1.45, targetGpuMs / actualGpuMs));
      const minBudget = this.mode === 'direct' ? 256 : 64;
      const maxBudget = this.mode === 'direct' ? 32768 : 6144;
      this.gpuWorkBudget = Math.max(minBudget, Math.min(maxBudget, this.gpuWorkBudget * ratio));
    }

    const frameStart = performance.now();

    // Check asynchronous occlusion query from previous frame
    if (this.queryInFlight) {
      if (this.queryGen !== this.renderGen) {
        this.queryInFlight = false;
      } else if (gl.getQueryParameter(this.activeQuery, gl.QUERY_RESULT_AVAILABLE)) {
        const anyActive = gl.getQueryParameter(this.activeQuery, gl.QUERY_RESULT);
        this.queryInFlight = false;
        if (!anyActive && this.queryTier === this.currentTier) {
          this._advanceTier();
          if (!this.isRendering) {
            this.display();
            return false;
          }
        }
      }
    }

    // Bind compute program & static uniforms once per frame
    const jitterList = AA_OFFSETS[this.aaTargetSamples] || AA_OFFSETS[1];
    const jitter = jitterList[this.currentAASample] || [0, 0];
    this._bindComputeProgram(jitter);

    gl.enable(gl.SCISSOR_TEST);

    let workDispatched = 0;
    const workBudget = Math.max(64, Math.round(this.gpuWorkBudget));

    // Process tiles in current tier within the GPU work budget
    while (this.isRendering) {
      const tier = BAYER_TIERS[this.currentTier];
      const tiles = tier.tiles;

      // Lock wave halfBatch at the start of each wave so every tile in the tier advances identically
      if (this.tierTileCursor === 0 || this.activeWaveHalfBatch <= 0) {
        const remaining = Math.max(1, this.maxIter - this.tierStepsDone[this.currentTier]);
        const maxSingleTileHalf = Math.max(
          16,
          Math.min(this.mode === 'direct' ? 1024 : 384, Math.floor(workBudget / 2))
        );
        this.activeWaveHalfBatch = Math.max(
          16,
          Math.min(this.tierWaveBatch, maxSingleTileHalf, Math.ceil(remaining / 2))
        );
      }
      const halfBatch = this.activeWaveHalfBatch;
      const tileWork = halfBatch * 2;

      if (this.mode === 'direct') {
        gl.uniform1i(this.uDirect.uBatchIters, halfBatch);
      } else {
        gl.uniform1i(this.uPerturb.uBatchIters, halfBatch);
      }

      // Advance tiles in Bayer order until GPU work budget or CPU budget expires
      while (this.tierTileCursor < tiles.length) {
        const tile = tiles[this.tierTileCursor];
        const vx = tile.ox * this.tileW;
        const vy = tile.oy * this.tileH;
        gl.viewport(vx, vy, this.tileW, this.tileH);
        gl.scissor(vx, vy, this.tileW, this.tileH);

        // Pass 1: buf[0] -> buf[1]
        this._dispatchTilePass(this.buffers[0], this.buffers[1]);
        // Pass 2: buf[1] -> buf[0] (canonical!)
        this._dispatchTilePass(this.buffers[1], this.buffers[0]);

        this.tierTileCursor++;
        workDispatched += tileWork;

        if (workDispatched >= workBudget || performance.now() - frameStart >= cpuBudgetMs) {
          break;
        }
      }

      if (this.tierTileCursor < tiles.length) {
        // Yield to browser so Display Shader renders newly diverged tiles live at 60fps!
        break;
      }

      // Full wave across all tiles of this tier completed
      this.tierTileCursor = 0;
      this.tierStepsDone[this.currentTier] += tileWork;
      // Gently ramp batch size while keeping single-frame latency strictly bounded
      this.tierWaveBatch = Math.min(
        this.mode === 'direct' ? 1024 : 384,
        Math.round(this.tierWaveBatch * 1.4)
      );

      if (this.tierStepsDone[this.currentTier] >= this.maxIter) {
        this._advanceTier();
      } else {
        // Issue asynchronous GPU occlusion query to detect early convergence (BLA skips / fast escapes)
        if (!this.queryInFlight) {
          this._issueTierActiveQuery(this.currentTier);
        }
        // Always yield after a wave on high-iteration tiers so live divergence is visible
        break;
      }

      if (workDispatched >= workBudget || performance.now() - frameStart >= cpuBudgetMs) {
        break;
      }
    }

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Update live progress telemetry
    this._updateProgressStats();

    // Render live display to screen immediately so diverging pixels pop into color!
    this.hasRenderedAnyFrame = true;
    this.display();
    this.stats.framesRendered++;

    // Insert non-blocking fence sync & flush so next frame measures true GPU completion
    if (this.isRendering) {
      this.frameFence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      this.fenceSubmitTime = performance.now();
      gl.flush();
    }

    return this.isRendering;
  }

  _bindComputeProgram(jitter) {
    const gl = this.gl;
    const pixStepFE = feNormalize(this.viewport.scaleFE.m / this.screenH, this.viewport.scaleFE.e);

    if (this.mode === 'direct') {
      gl.useProgram(this.progDirect);
      gl.uniform2i(this.uDirect.uScreenSize, this.screenW, this.screenH);
      gl.uniform2i(this.uDirect.uTileSize, this.tileW, this.tileH);
      const cx = feToNumber(bfToFloatExp(this.viewport.centerRe, this.viewport.precision));
      const cy = feToNumber(bfToFloatExp(this.viewport.centerIm, this.viewport.precision));
      gl.uniform2f(this.uDirect.uCenter, cx, cy);
      gl.uniform1f(this.uDirect.uPixelStep, feToNumber(pixStepFE));
      gl.uniform2f(this.uDirect.uJitter, jitter[0], jitter[1]);
      gl.uniform1i(this.uDirect.uMaxIter, this.maxIter);
    } else {
      const od = this.orbitData;
      gl.useProgram(this.progPerturb);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.orbitTex);
      gl.uniform1i(this.uPerturb.uOrbitTex, 3);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.blaTex);
      gl.uniform1i(this.uPerturb.uBlaTex, 4);

      gl.uniform1i(this.uPerturb.uRefLen, od.refLen);
      gl.uniform1i(this.uPerturb.uUseBLA, this.useBLA && od.blaMaxLevel > 0 ? 1 : 0);
      gl.uniform1i(this.uPerturb.uBlaMaxLevel, od.blaMaxLevel);
      gl.uniform1iv(this.uPerturb.uBlaOffsets, od.blaOffsets);
      gl.uniform1iv(this.uPerturb.uBlaCounts, od.blaCounts);

      gl.uniform2i(this.uPerturb.uScreenSize, this.screenW, this.screenH);
      gl.uniform2i(this.uPerturb.uTileSize, this.tileW, this.tileH);

      gl.uniform1f(this.uPerturb.uOffReM, od.offsetReFE.m);
      gl.uniform1i(this.uPerturb.uOffReE, od.offsetReFE.e);
      gl.uniform1f(this.uPerturb.uOffImM, od.offsetImFE.m);
      gl.uniform1i(this.uPerturb.uOffImE, od.offsetImFE.e);

      gl.uniform1f(this.uPerturb.uPixelStepM, pixStepFE.m);
      gl.uniform1i(this.uPerturb.uPixelStepE, pixStepFE.e);
      gl.uniform2f(this.uPerturb.uJitter, jitter[0], jitter[1]);
      gl.uniform1i(this.uPerturb.uMaxIter, this.maxIter);
    }
  }

  _dispatchTilePass(src, dst) {
    const gl = this.gl;
    const u = this.mode === 'direct' ? this.uDirect : this.uPerturb;

    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, src.stateA);
    gl.uniform1i(u.uStateA, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, src.stateB);
    gl.uniform1i(u.uStateB, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, src.result);
    gl.uniform1i(u.uResult, 2);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _issueTierActiveQuery(tierIdx) {
    const gl = this.gl;
    const tiles = BAYER_TIERS[tierIdx].tiles;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.buffers[1].fbo);
    gl.colorMask(false, false, false, false);
    gl.useProgram(this.progActiveCheck);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.buffers[0].stateB);
    gl.uniform1i(this.uActiveCheck.uStateBTex, 0);

    gl.beginQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE, this.activeQuery);
    for (let i = 0; i < tiles.length; i++) {
      const tile = tiles[i];
      const vx = tile.ox * this.tileW;
      const vy = tile.oy * this.tileH;
      gl.viewport(vx, vy, this.tileW, this.tileH);
      gl.scissor(vx, vy, this.tileW, this.tileH);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.endQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE);

    gl.colorMask(true, true, true, true);
    this.queryInFlight = true;
    this.queryTier = tierIdx;
    this.queryGen = this.renderGen;

    // Re-bind compute program for any subsequent work in this frame
    const jitterList = AA_OFFSETS[this.aaTargetSamples] || AA_OFFSETS[1];
    this._bindComputeProgram(jitterList[this.currentAASample] || [0, 0]);
  }

  _advanceTier() {
    this.queryInFlight = false;

    if (this.currentTier < 3) {
      this.currentTier++;
      this.tierTileCursor = 0;
      this.tierWaveBatch = this.mode === 'direct' ? 256 : 128;
      // Re-bind compute program if we're continuing
      if (this.isRendering) {
        const jitterList = AA_OFFSETS[this.aaTargetSamples] || AA_OFFSETS[1];
        this._bindComputeProgram(jitterList[this.currentAASample] || [0, 0]);
      }
      return;
    }

    // Completed 1x1 tier for current AA sample!
    if (this.aaTargetSamples > 1) {
      this._storeAASampleLayer(this.currentAASample);
      this.currentAASample++;
      if (this.currentAASample < this.aaTargetSamples) {
        // Start next jittered AA sample cleanly (preserving completed SSAA layers on screen!)
        this._clearComputeTarget(this.buffers[0]);
        this.currentTier = 0;
        this.tierStepsDone = [0, 0, 0, 0];
        this.tierTileCursor = 0;
        this.tierWaveBatch = this.mode === 'direct' ? 512 : 256;
        const jitterList = AA_OFFSETS[this.aaTargetSamples] || AA_OFFSETS[1];
        this._bindComputeProgram(jitterList[this.currentAASample] || [0, 0]);
        this.gl.enable(this.gl.SCISSOR_TEST);
        return;
      }
    }

    // Entire render (including any SSAA) is DONE!
    this.isRendering = false;
    this.stats.lastRenderMs = performance.now() - this.stats.renderStartMs;
    this.stats.tierLabel = this.aaTargetSamples > 1 ? `SSAA ${this.aaTargetSamples}×` : '1×1';
    this.stats.progressPct = 100;

    // Update visual cache snapshot so future pans/zooms start from this crisp frame
    this.captureVisualCache(this.viewport);
  }

  _storeAASampleLayer(layerIdx) {
    const gl = this.gl;
    this._ensureAaSamplesArray(this.aaTargetSamples);

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.aaLayerFbo);
    gl.framebufferTextureLayer(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      this.aaSamplesTex,
      0,
      layerIdx
    );
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, this.screenW, this.screenH);

    gl.useProgram(this.progUnpackAA);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.buffers[0].result);
    gl.uniform1i(this.uUnpackAA.uResultTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.buffers[0].stateB);
    gl.uniform1i(this.uUnpackAA.uStateBTex, 1);

    gl.uniform2i(this.uUnpackAA.uScreenSize, this.screenW, this.screenH);
    gl.uniform2i(this.uUnpackAA.uTileSize, this.tileW, this.tileH);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.aaSamplesCompleted = layerIdx + 1;
  }

  _updateProgressStats() {
    if (!this.isRendering) return;

    const weights = [0.04, 0.12, 0.30, 1.0];
    const prevW = this.currentTier === 0 ? 0 : weights[this.currentTier - 1];
    const curW = weights[this.currentTier];
    const tiles = BAYER_TIERS[this.currentTier].tiles;

    // Continuous effective iterations across this tier:
    // completed full waves + fractional progress of the active wave (never drops on wave reset!)
    const waveSize = Math.max(1, (this.activeWaveHalfBatch || this.tierWaveBatch) * 2);
    const effectiveSteps = Math.min(
      this.maxIter,
      this.tierStepsDone[this.currentTier] + (this.tierTileCursor / tiles.length) * waveSize
    );
    const localFrac = Math.min(1, effectiveSteps / Math.max(1, this.maxIter));
    const sampleFrac = prevW + (curW - prevW) * localFrac;

    let totalFrac;
    if (this.aaTargetSamples > 1) {
      totalFrac = (this.currentAASample + sampleFrac) / this.aaTargetSamples;
      this.stats.tierLabel =
        this.currentAASample === 0
          ? BAYER_TIERS[this.currentTier].name
          : `SSAA ${this.currentAASample + 1}/${this.aaTargetSamples}`;
    } else {
      totalFrac = sampleFrac;
      this.stats.tierLabel = BAYER_TIERS[this.currentTier].name;
    }

    const nextPct = Math.min(99, Math.floor(totalFrac * 100));
    this.stats.progressPct = Math.max(this.stats.progressPct, nextPct);
  }

  /**
   * Render current state to the visible canvas (takes < 0.5ms, safe to call at 60fps
   * whenever shader parameters, gradient stops, or animation offset change!).
   */
  display() {
    if (!this.buffers) return;
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    this._drawDisplayInternal(this.viewport);
  }

  _drawDisplayInternal(vp) {
    const gl = this.gl;
    const p = this.shaderParams;

    gl.useProgram(this.progDisplay);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.buffers[0].result);
    gl.uniform1i(this.uDisplay.uResultTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.buffers[0].stateB);
    gl.uniform1i(this.uDisplay.uStateBTex, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.gradientTex);
    gl.uniform1i(this.uDisplay.uGradientTex, 2);

    const cacheTex = this.cacheTargets ? this.cacheTargets[this.cacheReadIdx].tex : null;
    const xform = cacheTex ? this._computeCacheTransform(vp) : { hasCache: false, scale: 1, offX: 0, offY: 0 };
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, xform.hasCache && cacheTex ? cacheTex : this.gradientTex);
    gl.uniform1i(this.uDisplay.uCacheTex, 3);

    const aaCount = this.aaSamplesTex ? this.aaSamplesCompleted : 0;
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, aaCount > 0 ? this.aaSamplesTex : this.dummyAaArrayTex);
    gl.uniform1i(this.uDisplay.uAaSamplesTex, 4);

    gl.uniform2i(this.uDisplay.uScreenSize, this.screenW, this.screenH);
    gl.uniform2i(this.uDisplay.uTileSize, this.tileW, this.tileH);
    gl.uniform2f(this.uDisplay.uCanvasSize, this.canvas.width, this.canvas.height);

    gl.uniform1i(this.uDisplay.uHasCache, xform.hasCache ? 1 : 0);
    gl.uniform2f(this.uDisplay.uCacheOffset, xform.offX, xform.offY);
    gl.uniform1f(this.uDisplay.uCacheScale, xform.scale);

    gl.uniform1i(this.uDisplay.uAaSampleCount, aaCount);
    gl.uniform1f(this.uDisplay.uGradScale, p.gradScale);
    gl.uniform1f(this.uDisplay.uGradOffset, p.gradOffset);
    gl.uniform1i(this.uDisplay.uColorCurve, p.colorCurve);
    gl.uniform1i(this.uDisplay.uWrapMode, p.wrapMode);
    const zoomLog10 = vp ? Math.max(0, feLog10(feDiv(feFromNumber(3.0), vp.scaleFE))) : 0;
    gl.uniform1f(this.uDisplay.uRelief, p.relief);
    gl.uniform1f(this.uDisplay.uReliefRadius, p.reliefRadius);
    gl.uniform1f(this.uDisplay.uZoomLog10, Number.isFinite(zoomLog10) ? zoomLog10 : 0);
    gl.uniform1f(this.uDisplay.uLightAngle, p.lightAngle);
    gl.uniform3f(
      this.uDisplay.uInteriorColor,
      p.interiorColor[0],
      p.interiorColor[1],
      p.interiorColor[2]
    );

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
