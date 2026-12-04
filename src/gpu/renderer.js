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
  PERTURB_FAST_FS,
  PERTURB_COMPUTE_FS,
  REPROJECT_CACHE_FS,
  DISPLAY_FS,
  CACHE_BLIT_FS,
  ACTIVE_CHECK_FS,
  UNPACK_AA_LAYER_FS,
  COPY_BATCH_TILE_FS,
} from './shaders.js';

import { feToNumber, feDiv, feNormalize, feLog10, feFromNumber } from '../math/floatexp.js';
import { bfRescale, bfToFloatExp } from '../math/bigfixed.js';

const ORBIT_TEX_W = 4096;
const BLA_TEX_W = 4096; // 2048 BLA nodes per row (2 RGBA32F texels per node in FloatExp2 mode)
const BATCH_TILE_SIZE = 256; // 256x256 contiguous tiles = 65,536 threads for 100% GPU occupancy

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

    // Contiguous 256x256 tile-batch scratch ping-pong targets (lazy allocated on first batch render)
    this.batchScratch = null;
    this.renderStyle = 'progressive'; // 'progressive' | 'batch'
    this.batchTiles = [];
    this.batchTileIdx = 0;
    this.batchTileSteps = 0;
    this.batchStepsBudget = 2048;

    // Fast hardware float32 perturbation path state (auto-selected when exponents stay safe)
    this.perturbFastMode = false;
    this.juliaMode = false;
    this.juliaC = [0, 0];
    this.atlasJuliaMode = false;
    this.atlasJuliaKey = '';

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

    // Empirical GPU time-cost profile learned from lower-res passes (8x8 -> 4x4 -> 2x2)
    // so progress bar advances proportionally to actual computational cost & wall-clock time
    this.tierStartMs = 0;
    this.tierCostCurve = [[], [], [], []];
    this.tierCumMsPerTile = [0, 0, 0, 0];
    this.learnedProfile = null;
    this.pendingCostSlice = null;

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
      engineDetail: 'Direct GPU',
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
      'uScreenSize', 'uTileSize', 'uTileMode', 'uTileOrigin',
      'uCenter', 'uPixelStep', 'uJitter',
      'uJuliaMode', 'uJuliaC',
      'uMaxIter', 'uBatchIters',
    ]);

    this.progPerturbFast = createProgram(gl, FULLSCREEN_VS, PERTURB_FAST_FS);
    this.uPerturbFast = getUniforms(gl, this.progPerturbFast, [
      'uStateA', 'uStateB', 'uResult',
      'uOrbitFastTex', 'uBlaABTex', 'uBlaRadTex',
      'uRefLen', 'uJuliaMode', 'uRebaseIdx', 'uRebaseLen',
      'uUseBLA', 'uBlaMaxLevel', 'uBlaOffsets', 'uBlaCounts',
      'uScreenSize', 'uTileSize', 'uTileMode', 'uTileOrigin',
      'uRefOffset', 'uPixelStep', 'uJitter',
      'uMaxIter', 'uBatchIters',
    ]);

    this.progPerturb = createProgram(gl, FULLSCREEN_VS, PERTURB_COMPUTE_FS);
    this.uPerturb = getUniforms(gl, this.progPerturb, [
      'uStateA', 'uStateB', 'uResult',
      'uOrbitTex', 'uBlaTex',
      'uRefLen', 'uJuliaMode', 'uRebaseIdx', 'uRebaseLen',
      'uUseBLA', 'uBlaMaxLevel', 'uBlaOffsets', 'uBlaCounts',
      'uScreenSize', 'uTileSize', 'uTileMode', 'uTileOrigin',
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

    this.progCopyBatchTile = createProgram(gl, FULLSCREEN_VS, COPY_BATCH_TILE_FS);
    this.uCopyBatchTile = getUniforms(gl, this.progCopyBatchTile, [
      'uTileResultTex', 'uTileStateBTex', 'uTileOrigin',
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

    // BLA binary tree texture (RGBA32F for FloatExp2 mode)
    this.blaTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.blaTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 2, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(8));

    // Fast hardware float32 orbit (RG32F) + split BLA AB (RGBA32F) and Radius (R32F)
    const makeNearestTex = (intFmt, fmt, w, data) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, intFmt, w, 1, 0, fmt, gl.FLOAT, data);
      return tex;
    };
    this.orbitFastTex = makeNearestTex(gl.RG32F, gl.RG, 1, new Float32Array(2));
    this.blaABTex = makeNearestTex(gl.RGBA32F, gl.RGBA, 1, new Float32Array(4));
    this.blaRadTex = makeNearestTex(gl.R32F, gl.RED, 1, new Float32Array(1));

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
   * Check whether viewport step and reference orbit stay safely within normal IEEE-754 float32
   * bounds so we can run the hardware vec2 fast perturbation path (~2-4x faster).
   */
  _canUseFastFloat32(data, pixelStepFE) {
    if (!pixelStepFE || pixelStepFE.e < -90) return false;
    // Only reject if offset is huge (> 2^10); tiny offsets (center right on top of nucleus!)
    // safely round toward 0 well below subpixel precision in float32.
    if (data.offsetReFE.m !== 0 && data.offsetReFE.e > 10) return false;
    if (data.offsetImFE.m !== 0 && data.offsetImFE.e > 10) return false;

    // Any orbit point with ze < pixelStepFE.e - 28 (e.g. exact nucleus Z_p ~ 2^-180) is >28 bits
    // below a single pixel and rounds cleanly to 0 in float32 with zero loss. Only reject if a
    // significant orbit point falls below normal float32 range (-118).
    const sigFloor = pixelStepFE.e - 28;
    const orbit = data.orbit;
    const count = data.totalOrbitPoints || (data.refLen + 1);
    for (let i = 0; i < count; i++) {
      const ze = orbit[i * 4 + 2];
      if (ze > -500000 && ze >= sigFloor && (ze < -118 || ze > 12)) {
        return false;
      }
    }
    return true;
  }

  /**
   * Upload arbitrary-precision reference orbit & BLA tree produced by CPU worker.
   * Automatically selects the fast hardware float32 path when exponents stay within safe bounds,
   * or the full arbitrary-exponent FloatExp2 path at extreme depths.
   */
  uploadOrbitAndBLA(data, pixelStepFE) {
    const gl = this.gl;
    this.orbitData = data;
    const count = data.totalOrbitPoints || (data.refLen + 1);
    const nodeCount = Math.max(1, data.blaNodeCount);

    this.perturbFastMode = this._canUseFastFloat32(data, pixelStepFE);

    if (this.perturbFastMode) {
      // Upload compact RG32F orbit (half bandwidth, zero FloatExp2 decode in GPU inner loop)
      const rows = Math.max(1, Math.ceil(count / ORBIT_TEX_W));
      const fastOrbit = new Float32Array(ORBIT_TEX_W * rows * 2);
      const src = data.orbit;
      for (let i = 0; i < count; i++) {
        const b = i * 4;
        const ze = src[b + 2];
        if (ze > -500000) {
          const sc = Math.pow(2, ze);
          fastOrbit[i * 2] = src[b] * sc;
          fastOrbit[i * 2 + 1] = src[b + 1] * sc;
        }
      }
      gl.bindTexture(gl.TEXTURE_2D, this.orbitFastTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, ORBIT_TEX_W, rows, 0, gl.RG, gl.FLOAT, fastOrbit);

      // Upload split BLA AB (RGBA32F) and Radius (R32F, 4 bytes/node for ultra-fast miss reject)
      const blaRows = Math.max(1, Math.ceil(nodeCount / ORBIT_TEX_W));
      const blaAB = new Float32Array(ORBIT_TEX_W * blaRows * 4);
      const blaRad = new Float32Array(ORBIT_TEX_W * blaRows);
      const bsrc = data.blaData;
      for (let i = 0; i < data.blaNodeCount; i++) {
        const b = i * 8;
        const rM = bsrc[b + 6];
        if (rM <= 0) continue;
        const ae = bsrc[b + 4];
        const be = bsrc[b + 5];
        const re = bsrc[b + 7];
        // Skip any individual unreachable node whose exponents would overflow/underflow float32
        if (ae < -118 || ae > 118 || be < -118 || be > 118 || re < -118 || re > 118) {
          continue;
        }
        const sa = Math.pow(2, ae);
        const sb = Math.pow(2, be);
        const sr = Math.pow(2, re);
        blaAB[i * 4] = bsrc[b] * sa;
        blaAB[i * 4 + 1] = bsrc[b + 1] * sa;
        blaAB[i * 4 + 2] = bsrc[b + 2] * sb;
        blaAB[i * 4 + 3] = bsrc[b + 3] * sb;
        blaRad[i] = rM * sr;
      }
      gl.bindTexture(gl.TEXTURE_2D, this.blaABTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, ORBIT_TEX_W, blaRows, 0, gl.RGBA, gl.FLOAT, blaAB);
      gl.bindTexture(gl.TEXTURE_2D, this.blaRadTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, ORBIT_TEX_W, blaRows, 0, gl.RED, gl.FLOAT, blaRad);
      return;
    }

    // Full arbitrary-exponent FloatExp2 path: Upload Z_0..Z_refLen quads into RGBA32F (width 4096)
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

  _buildBatchTiles() {
    const cols = Math.ceil(this.screenW / BATCH_TILE_SIZE);
    const rows = Math.ceil(this.screenH / BATCH_TILE_SIZE);
    const cx = this.screenW * 0.5;
    const cy = this.screenH * 0.5;
    const list = [];
    for (let ty = 0; ty < rows; ty++) {
      for (let tx = 0; tx < cols; tx++) {
        const x = tx * BATCH_TILE_SIZE;
        const y = ty * BATCH_TILE_SIZE;
        const w = Math.min(BATCH_TILE_SIZE, this.screenW - x);
        const h = Math.min(BATCH_TILE_SIZE, this.screenH - y);
        const d2 = (x + w * 0.5 - cx) ** 2 + (y + h * 0.5 - cy) ** 2;
        list.push({ x, y, w, h, d2 });
      }
    }
    list.sort((a, b) => a.d2 - b.d2);
    return list;
  }

  _clearAaLayer(layerIdx, sentinel = -2.0) {
    const gl = this.gl;
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.aaLayerFbo);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.aaSamplesTex, 0, layerIdx);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, this.screenW, this.screenH);
    gl.clearBufferfv(gl.COLOR, 0, [sentinel, 0, 0, 0]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _clearBatchScratch(w, h) {
    const gl = this.gl;
    const target = this.batchScratch[0];
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.enable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, w, h);
    gl.scissor(0, 0, w, h);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferiv(gl.COLOR, 1, [-1000000, 0, 0, 0]);
    gl.clearBufferfv(gl.COLOR, 2, [0, 0, 0, 0]);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _copyCompletedBatchTile(tile, layerIdx) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.aaLayerFbo);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.aaSamplesTex, 0, layerIdx);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.enable(gl.SCISSOR_TEST);
    gl.viewport(tile.x, tile.y, tile.w, tile.h);
    gl.scissor(tile.x, tile.y, tile.w, tile.h);

    gl.useProgram(this.progCopyBatchTile);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.batchScratch[0].result);
    gl.uniform1i(this.uCopyBatchTile.uTileResultTex, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.batchScratch[0].stateB);
    gl.uniform1i(this.uCopyBatchTile.uTileStateBTex, 1);
    gl.uniform2i(this.uCopyBatchTile.uTileOrigin, tile.x, tile.y);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _issueBatchTileQuery(tile) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.batchScratch[1].fbo);
    gl.colorMask(false, false, false, false);
    gl.enable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, tile.w, tile.h);
    gl.scissor(0, 0, tile.w, tile.h);
    gl.useProgram(this.progActiveCheck);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.batchScratch[0].stateB);
    gl.uniform1i(this.uActiveCheck.uStateBTex, 0);

    gl.beginQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE, this.activeQuery);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.endQuery(gl.ANY_SAMPLES_PASSED_CONSERVATIVE);

    gl.colorMask(true, true, true, true);
    gl.disable(gl.SCISSOR_TEST);
    this.queryInFlight = true;
    this.queryTier = this.batchTileIdx;
    this.queryGen = this.renderGen;
  }

  /**
   * Begin a new render for `viewport` in either 'progressive' (Bayer 60fps) or 'batch' (contiguous 256x256 tiles) mode!
   */
  startRender({
    viewport,
    mode,
    maxIter,
    aaSamples,
    useBLA,
    orbitData,
    sameRefOrbit = false,
    renderStyle = 'progressive',
    juliaMode = false,
    juliaC = [0, 0],
    juliaKey = '',
  }) {
    const gl = this.gl;
    this.renderGen++;
    this.queryInFlight = false;
    if (this.frameFence) {
      gl.deleteSync(this.frameFence);
      this.frameFence = null;
    }
    this.mode = mode;
    this.renderStyle = renderStyle;
    this.juliaMode = juliaMode;
    this.juliaC = juliaC;
    this.maxIter = maxIter;
    this.aaTargetSamples = aaSamples || 1;
    this.useBLA = useBLA;
    this.currentAASample = 0;
    this.aaSamplesCompleted = 0;
    this.perturbFastMode = false;
    this.hasRenderedAnyFrame = false;

    const pixStepFE = feNormalize(viewport.scaleFE.m / this.screenH, viewport.scaleFE.e);
    if (orbitData) {
      this.uploadOrbitAndBLA(orbitData, pixStepFE);
    }

    const prefix = juliaMode ? 'Julia ' : '';
    this.stats.engineDetail =
      mode === 'direct'
        ? `${prefix}Direct F32 GPU`
        : this.perturbFastMode
          ? `${prefix}Perturb Fast F32`
          : `${prefix}Perturb FloatExp2`;

    this.viewport = {
      centerRe: viewport.centerRe,
      centerIm: viewport.centerIm,
      scaleFE: { m: viewport.scaleFE.m, e: viewport.scaleFE.e },
      precision: viewport.precision,
    };

    // Contiguous 256x256 Tile-Batch Mode (maximum GPU occupancy & warp coherence for final renders!)
    if (renderStyle === 'batch') {
      if (!this.batchScratch) {
        this.batchScratch = [
          this._createComputeTarget(BATCH_TILE_SIZE, BATCH_TILE_SIZE),
          this._createComputeTarget(BATCH_TILE_SIZE, BATCH_TILE_SIZE),
        ];
      }
      this._ensureAaSamplesArray(Math.max(1, this.aaTargetSamples));
      this._clearAaLayer(0, -2.0);
      this.aaSamplesCompleted = 1; // Layer 0 active (unfinished tiles hold -2.0 -> cache backdrop)
      this.batchTiles = this._buildBatchTiles();
      this.batchTileIdx = 0;
      this.batchTileSteps = 0;
      this.batchStepsBudget = mode === 'direct' ? 8192 : this.perturbFastMode ? 4096 : 2048;
      if (this.batchTiles.length > 0) {
        this._clearBatchScratch(this.batchTiles[0].w, this.batchTiles[0].h);
      }
      this.atlasViewport = null;
      this.isRendering = true;
      this.stats.reusedPct = 0;
      this.stats.renderStartMs = performance.now();
      this.stats.tierLabel = this.aaTargetSamples > 1 ? `Batch 1/${this.aaTargetSamples}` : 'Batch';
      this.stats.progressPct = 0;
      return;
    }

    // Progressive Bayer Mode: start with snappy 60fps per-frame GPU work budget
    this.gpuWorkBudget = mode === 'direct' ? 2048 : this.perturbFastMode ? 1024 : 384;

    // Attempt exact pixel reuse from previous atlas if scale is unchanged (pure pan or maxIter increase!)
    let reusedPct = 0;
    let canReuse = false;
    let shiftX = 0;
    let shiftY = 0;
    let keepState = false;

    if (
      this.atlasViewport &&
      this.buffers &&
      this.atlasJuliaMode === juliaMode &&
      (!juliaMode || this.atlasJuliaKey === juliaKey)
    ) {
      const prevVp = this.atlasViewport;
      const ratioFE = feDiv(viewport.scaleFE, prevVp.scaleFE);
      const ratio = feToNumber(ratioFE);
      if (Math.abs(ratio - 1.0) < 1e-6) {
        const P = Math.max(viewport.precision, prevVp.precision);
        const curRe = bfRescale(viewport.centerRe, viewport.precision, P);
        const curIm = bfRescale(viewport.centerIm, viewport.precision, P);
        const oldRe = bfRescale(prevVp.centerRe, prevVp.precision, P);
        const oldIm = bfRescale(prevVp.centerIm, prevVp.precision, P);

        const dReFE = bfToFloatExp(curRe - oldRe, P);
        const dImFE = bfToFloatExp(curIm - oldIm, P);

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

    this.atlasViewport = this.viewport;
    this.atlasJuliaMode = juliaMode;
    this.atlasJuliaKey = juliaKey;

    this.isRendering = true;
    this.currentTier = 0;
    this.tierStepsDone = [0, 0, 0, 0];
    this.tierTileCursor = 0;
    this.tierWaveBatch = mode === 'direct' ? 256 : this.perturbFastMode ? 256 : 128;
    this.activeWaveHalfBatch = 0;

    // Reset empirical lower-res cost-curve heuristic for this render
    this.tierStartMs = performance.now();
    this.tierCostCurve = [
      [{ steps: 0, cumMs: 0 }],
      [{ steps: 0, cumMs: 0 }],
      [{ steps: 0, cumMs: 0 }],
      [{ steps: 0, cumMs: 0 }],
    ];
    this.tierCumMsPerTile = [0, 0, 0, 0];
    this.learnedProfile = null;
    this.pendingCostSlice = null;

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
    if (this.renderStyle === 'batch') {
      return this._stepBatchFrame();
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

      // Feed measured real GPU slice duration into the current tier's empirical cost curve
      if (this.pendingCostSlice) {
        const { tier, endSteps } = this.pendingCostSlice;
        this.pendingCostSlice = null;
        const tierTiles = BAYER_TIERS[tier].tiles.length;
        this.tierCumMsPerTile[tier] += actualGpuMs / tierTiles;
        const curve = this.tierCostCurve[tier];
        const last = curve[curve.length - 1];
        if (endSteps > last.steps) {
          curve.push({ steps: endSteps, cumMs: this.tierCumMsPerTile[tier] });
        } else {
          last.cumMs = this.tierCumMsPerTile[tier];
        }
      }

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
    let sliceTier = this.currentTier;
    let sliceEndSteps = 0;
    let sliceHasWork = false;

    // Process tiles in current tier within the GPU work budget
    while (this.isRendering) {
      const tier = BAYER_TIERS[this.currentTier];
      const tiles = tier.tiles;

      // Lock wave halfBatch at the start of each wave so every tile in the tier advances identically
      if (this.tierTileCursor === 0 || this.activeWaveHalfBatch <= 0) {
        const remaining = Math.max(1, this.maxIter - this.tierStepsDone[this.currentTier]);
        const maxPerTileCap = this.mode === 'direct' ? 1024 : this.perturbFastMode ? 768 : 384;
        const maxSingleTileHalf = Math.max(16, Math.min(maxPerTileCap, Math.floor(workBudget / 2)));
        this.activeWaveHalfBatch = Math.max(
          16,
          Math.min(this.tierWaveBatch, maxSingleTileHalf, Math.ceil(remaining / 2))
        );
      }
      const halfBatch = this.activeWaveHalfBatch;
      const tileWork = halfBatch * 2;

      gl.uniform1i(this._activeComputeUniforms().uBatchIters, halfBatch);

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
        sliceTier = this.currentTier;
        sliceEndSteps = Math.min(
          this.maxIter,
          this.tierStepsDone[this.currentTier] + (this.tierTileCursor / tiles.length) * tileWork
        );
        sliceHasWork = true;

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
      sliceTier = this.currentTier;
      sliceEndSteps = Math.min(this.maxIter, this.tierStepsDone[this.currentTier]);
      // Gently ramp batch size while keeping single-frame latency strictly bounded
      this.tierWaveBatch = Math.min(
        this.mode === 'direct' ? 1024 : this.perturbFastMode ? 768 : 384,
        Math.round(this.tierWaveBatch * 1.4)
      );

      if (this.tierStepsDone[this.currentTier] >= this.maxIter) {
        sliceHasWork = false;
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
      this.pendingCostSlice = sliceHasWork ? { tier: sliceTier, endSteps: sliceEndSteps } : null;
      gl.flush();
    }

    return this.isRendering;
  }

  /**
   * High-throughput Contiguous 256x256 Tile-Batch Stepper (~110ms GPU slices):
   * - Tight 8x4 SIMD warp coherence and high L1 cache locality on uOrbitTex/uBlaTex
   * - Zero vsync idle bubbles (~90%+ GPU utilization)
   * - Finished exterior tiles are copied once to R32F aaSamplesTex and never re-scanned!
   */
  _stepBatchFrame() {
    const gl = this.gl;

    if (this.frameFence) {
      const status = gl.clientWaitSync(this.frameFence, 0, 0);
      if (status === gl.TIMEOUT_EXPIRED) {
        return true;
      }
      gl.deleteSync(this.frameFence);
      this.frameFence = null;

      const actualGpuMs = Math.max(1.0, performance.now() - this.fenceSubmitTime);
      this.lastGpuFrameMs = actualGpuMs;

      // Target ~110ms per GPU submission to eliminate vsync idle gaps while staying safe from TDR
      const targetGpuMs = 110.0;
      const ratio = Math.max(0.45, Math.min(1.8, targetGpuMs / actualGpuMs));
      const minSteps = 256;
      const maxSteps = this.mode === 'direct' ? 65536 : this.perturbFastMode ? 32768 : 16384;
      this.batchStepsBudget = Math.max(minSteps, Math.min(maxSteps, Math.round(this.batchStepsBudget * ratio)));
    }

    // Check asynchronous convergence query for the active 256x256 tile
    if (this.queryInFlight) {
      if (this.queryGen !== this.renderGen) {
        this.queryInFlight = false;
      } else if (gl.getQueryParameter(this.activeQuery, gl.QUERY_RESULT_AVAILABLE)) {
        const anyActive = gl.getQueryParameter(this.activeQuery, gl.QUERY_RESULT);
        this.queryInFlight = false;
        if (!anyActive && this.queryTier === this.batchTileIdx) {
          this._finishCurrentBatchTile();
          if (!this.isRendering) {
            this.display();
            return false;
          }
        }
      }
    }

    const jitterList = AA_OFFSETS[this.aaTargetSamples] || AA_OFFSETS[1];
    const jitter = jitterList[this.currentAASample] || [0, 0];
    this._bindComputeProgram(jitter, true);
    const u = this._activeComputeUniforms();

    let stepsDispatched = 0;
    const stepBudget = Math.max(256, this.batchStepsBudget);
    const maxSingleHalf = this.mode === 'direct' ? 4096 : this.perturbFastMode ? 2048 : 1024;

    while (this.isRendering && stepsDispatched < stepBudget) {
      const tile = this.batchTiles[this.batchTileIdx];
      gl.uniform2i(u.uTileOrigin, tile.x, tile.y);

      const remaining = Math.max(1, this.maxIter - this.batchTileSteps);
      const budgetLeft = Math.max(64, stepBudget - stepsDispatched);
      const halfBatch = Math.max(32, Math.min(maxSingleHalf, Math.ceil(budgetLeft / 2), Math.ceil(remaining / 2)));
      const passSteps = halfBatch * 2;

      gl.uniform1i(u.uBatchIters, halfBatch);
      gl.enable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, tile.w, tile.h);
      gl.scissor(0, 0, tile.w, tile.h);

      this._dispatchTilePass(this.batchScratch[0], this.batchScratch[1]);
      this._dispatchTilePass(this.batchScratch[1], this.batchScratch[0]);

      this.batchTileSteps += passSteps;
      stepsDispatched += passSteps;

      if (this.batchTileSteps >= this.maxIter) {
        this._finishCurrentBatchTile();
        if (this.isRendering) {
          const nextJitter = jitterList[this.currentAASample] || [0, 0];
          this._bindComputeProgram(nextJitter, true);
        }
      } else {
        // Issue occlusion query for early convergence (BLA skips / fast escapes) and yield for result
        if (!this.queryInFlight) {
          this._issueBatchTileQuery(tile);
        }
        break;
      }
    }

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Update monotonic progress bar for batch mode
    if (this.isRendering) {
      const totalTiles = Math.max(1, this.batchTiles.length);
      const tileProgress = Math.min(0.95, this.batchTileSteps / Math.max(1, this.maxIter));
      const sampleFrac = (this.batchTileIdx + tileProgress) / totalTiles;
      const totalFrac = (this.currentAASample + sampleFrac) / Math.max(1, this.aaTargetSamples);
      this.stats.tierLabel =
        this.aaTargetSamples > 1
          ? `Batch ${this.currentAASample + 1}/${this.aaTargetSamples}`
          : 'Batch';
      this.stats.progressPct = Math.max(this.stats.progressPct, Math.min(99, Math.floor(totalFrac * 100)));
    }

    this.hasRenderedAnyFrame = true;
    this.display();
    this.stats.framesRendered++;

    if (this.isRendering) {
      this.frameFence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      this.fenceSubmitTime = performance.now();
      gl.flush();
    }

    return this.isRendering;
  }

  _finishCurrentBatchTile() {
    const tile = this.batchTiles[this.batchTileIdx];
    this._copyCompletedBatchTile(tile, this.currentAASample);
    this.batchTileIdx++;
    this.batchTileSteps = 0;
    this.queryInFlight = false;

    if (this.batchTileIdx < this.batchTiles.length) {
      const nextTile = this.batchTiles[this.batchTileIdx];
      this._clearBatchScratch(nextTile.w, nextTile.h);
      return;
    }

    // Completed all tiles for this AA sample!
    this.currentAASample++;
    if (this.currentAASample < this.aaTargetSamples) {
      this._clearAaLayer(this.currentAASample, -2.0);
      this.aaSamplesCompleted = this.currentAASample + 1;
      this.batchTileIdx = 0;
      this.batchTileSteps = 0;
      const firstTile = this.batchTiles[0];
      this._clearBatchScratch(firstTile.w, firstTile.h);
      return;
    }

    // Entire Batch Render (including any SSAA) is DONE!
    this.isRendering = false;
    this.stats.lastRenderMs = performance.now() - this.stats.renderStartMs;
    this.stats.tierLabel = this.aaTargetSamples > 1 ? `Batch ${this.aaTargetSamples}×` : 'Batch';
    this.stats.progressPct = 100;
    this.captureVisualCache(this.viewport);
  }

  _activeComputeUniforms() {
    if (this.mode === 'direct') return this.uDirect;
    return this.perturbFastMode ? this.uPerturbFast : this.uPerturb;
  }

  _bindComputeProgram(jitter, isBatch = false) {
    const gl = this.gl;
    const pixStepFE = feNormalize(this.viewport.scaleFE.m / this.screenH, this.viewport.scaleFE.e);

    if (this.mode === 'direct') {
      gl.useProgram(this.progDirect);
      gl.uniform2i(this.uDirect.uScreenSize, this.screenW, this.screenH);
      gl.uniform2i(this.uDirect.uTileSize, this.tileW, this.tileH);
      gl.uniform1i(this.uDirect.uTileMode, isBatch ? 1 : 0);
      gl.uniform2i(this.uDirect.uTileOrigin, 0, 0);
      const cx = feToNumber(bfToFloatExp(this.viewport.centerRe, this.viewport.precision));
      const cy = feToNumber(bfToFloatExp(this.viewport.centerIm, this.viewport.precision));
      gl.uniform2f(this.uDirect.uCenter, cx, cy);
      gl.uniform1f(this.uDirect.uPixelStep, feToNumber(pixStepFE));
      gl.uniform2f(this.uDirect.uJitter, jitter[0], jitter[1]);
      gl.uniform1i(this.uDirect.uJuliaMode, this.juliaMode ? 1 : 0);
      gl.uniform2f(this.uDirect.uJuliaC, this.juliaC[0], this.juliaC[1]);
      gl.uniform1i(this.uDirect.uMaxIter, this.maxIter);
    } else if (this.perturbFastMode) {
      const od = this.orbitData;
      const u = this.uPerturbFast;
      gl.useProgram(this.progPerturbFast);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.orbitFastTex);
      gl.uniform1i(u.uOrbitFastTex, 3);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.blaABTex);
      gl.uniform1i(u.uBlaABTex, 4);

      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, this.blaRadTex);
      gl.uniform1i(u.uBlaRadTex, 5);

      gl.uniform1i(u.uRefLen, od.refLen);
      gl.uniform1i(u.uJuliaMode, this.juliaMode ? 1 : 0);
      gl.uniform1i(u.uRebaseIdx, od.rebaseIdx || 0);
      gl.uniform1i(u.uRebaseLen, od.rebaseLen ?? od.refLen);
      gl.uniform1i(u.uUseBLA, this.useBLA && od.blaMaxLevel > 0 ? 1 : 0);
      gl.uniform1i(u.uBlaMaxLevel, od.blaMaxLevel);
      gl.uniform1iv(u.uBlaOffsets, od.blaOffsets);
      gl.uniform1iv(u.uBlaCounts, od.blaCounts);

      gl.uniform2i(u.uScreenSize, this.screenW, this.screenH);
      gl.uniform2i(u.uTileSize, this.tileW, this.tileH);
      gl.uniform1i(u.uTileMode, isBatch ? 1 : 0);
      gl.uniform2i(u.uTileOrigin, 0, 0);

      gl.uniform2f(u.uRefOffset, feToNumber(od.offsetReFE), feToNumber(od.offsetImFE));
      gl.uniform1f(u.uPixelStep, feToNumber(pixStepFE));
      gl.uniform2f(u.uJitter, jitter[0], jitter[1]);
      gl.uniform1i(u.uMaxIter, this.maxIter);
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
      gl.uniform1i(this.uPerturb.uJuliaMode, this.juliaMode ? 1 : 0);
      gl.uniform1i(this.uPerturb.uRebaseIdx, od.rebaseIdx || 0);
      gl.uniform1i(this.uPerturb.uRebaseLen, od.rebaseLen ?? od.refLen);
      gl.uniform1i(this.uPerturb.uUseBLA, this.useBLA && od.blaMaxLevel > 0 ? 1 : 0);
      gl.uniform1i(this.uPerturb.uBlaMaxLevel, od.blaMaxLevel);
      gl.uniform1iv(this.uPerturb.uBlaOffsets, od.blaOffsets);
      gl.uniform1iv(this.uPerturb.uBlaCounts, od.blaCounts);

      gl.uniform2i(this.uPerturb.uScreenSize, this.screenW, this.screenH);
      gl.uniform2i(this.uPerturb.uTileSize, this.tileW, this.tileH);
      gl.uniform1i(this.uPerturb.uTileMode, isBatch ? 1 : 0);
      gl.uniform2i(this.uPerturb.uTileOrigin, 0, 0);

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
    const u = this._activeComputeUniforms();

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

  _finalizeTierProfile(tierIdx) {
    const finalSteps = Math.max(1, this.tierStepsDone[tierIdx]);
    const hitMaxIter = this.tierStepsDone[tierIdx] >= this.maxIter;
    const curve = this.tierCostCurve[tierIdx];
    const tilesCount = BAYER_TIERS[tierIdx].tiles.length;

    if (this.tierCumMsPerTile[tierIdx] <= 0 || curve.length <= 1) {
      const elapsedPerTile = Math.max(0.5, performance.now() - this.tierStartMs) / tilesCount;
      this.tierCumMsPerTile[tierIdx] = elapsedPerTile;
      curve.length = 1;
      curve.push({ steps: finalSteps, cumMs: elapsedPerTile });
    } else {
      const last = curve[curve.length - 1];
      if (finalSteps > last.steps) {
        curve.push({ steps: finalSteps, cumMs: last.cumMs });
      }
    }

    this.learnedProfile = {
      points: curve.map((p) => ({ steps: p.steps, cumMs: p.cumMs })),
      totalMs: Math.max(0.01, curve[curve.length - 1].cumMs),
      totalSteps: finalSteps,
      hitMaxIter,
    };
  }

  _advanceTier() {
    this.queryInFlight = false;
    this.pendingCostSlice = null;
    this._finalizeTierProfile(this.currentTier);
    this.tierStartMs = performance.now();

    if (this.currentTier < 3) {
      this.currentTier++;
      this.tierTileCursor = 0;
      this.tierWaveBatch = this.mode === 'direct' ? 256 : 128;
      this.activeWaveHalfBatch = 0;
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
        // Start next jittered AA sample cleanly (preserving completed SSAA layers and learned 1x1 cost profile!)
        this._clearComputeTarget(this.buffers[0]);
        this.currentTier = 0;
        this.tierStepsDone = [0, 0, 0, 0];
        this.tierTileCursor = 0;
        this.tierWaveBatch = this.mode === 'direct' ? 512 : 256;
        this.activeWaveHalfBatch = 0;
        this.tierCostCurve = [
          [{ steps: 0, cumMs: 0 }],
          [{ steps: 0, cumMs: 0 }],
          [{ steps: 0, cumMs: 0 }],
          [{ steps: 0, cumMs: 0 }],
        ];
        this.tierCumMsPerTile = [0, 0, 0, 0];
        this.tierStartMs = performance.now();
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

  _estimateTierLocalFrac(effectiveSteps) {
    const prof = this.learnedProfile;
    if (!prof || prof.totalMs <= 0 || prof.totalSteps <= 0) {
      // Tier 0 (8x8 = 1/64 of pixels) before any lower-res heuristic is available
      return Math.min(1, Math.pow(effectiveSteps / Math.max(1, this.maxIter), 0.5));
    }

    if (effectiveSteps <= prof.totalSteps) {
      // Interpolate cumulative GPU compute cost learned from the previous lower-res pass!
      const pts = prof.points;
      let costMs = prof.totalMs;
      for (let i = 1; i < pts.length; i++) {
        if (effectiveSteps <= pts[i].steps) {
          const p0 = pts[i - 1];
          const p1 = pts[i];
          const span = Math.max(1e-6, p1.steps - p0.steps);
          const t = (effectiveSteps - p0.steps) / span;
          costMs = p0.cumMs + (p1.cumMs - p0.cumMs) * t;
          break;
        }
      }
      const rawFrac = Math.max(0, Math.min(1, costMs / prof.totalMs));
      // Reserve 6% headroom if the lower-res pass converged before maxIter (in case a finer
      // sub-pixel filament needs extra steps at higher resolution).
      return prof.hitMaxIter ? rawFrac : rawFrac * 0.94;
    }

    // Asymptotically advance through the reserved tail if higher-res discovers deeper pixels
    const over = effectiveSteps - prof.totalSteps;
    const tailScale = Math.max(256, prof.totalSteps * 0.35);
    return 0.94 + 0.055 * (1 - Math.exp(-over / tailScale));
  }

  _updateProgressStats() {
    if (!this.isRendering) return;

    // Exact pixel-proportion tier weights: 1/64 (8x8), 4/64 (4x4), 16/64 (2x2), 64/64 (1x1)
    const weights = [1 / 64, 4 / 64, 16 / 64, 1.0];
    const prevW = this.currentTier === 0 ? 0 : weights[this.currentTier - 1];
    const curW = weights[this.currentTier];
    const tiles = BAYER_TIERS[this.currentTier].tiles;

    // Continuous effective GPU steps across this tier (never resets backwards between waves!)
    const waveSize = Math.max(1, (this.activeWaveHalfBatch || this.tierWaveBatch) * 2);
    const effectiveSteps = Math.min(
      this.maxIter,
      this.tierStepsDone[this.currentTier] + (this.tierTileCursor / tiles.length) * waveSize
    );
    const localFrac = this._estimateTierLocalFrac(effectiveSteps);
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
