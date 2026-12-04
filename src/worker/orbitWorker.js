// CPU Worker: Arbitrary-precision reference orbit (BigInt fixed-point with 2-mul squaring),
// Newton-Raphson period finding, and Bilinear Approximation (BLA) binary tree construction.

import {
  feFromNumber,
  feNormalize,
  feMul,
  feDiv,
  feAdd,
  feSub,
  feMin,
  feLt,
  feScale,
  fecZero,
  fecNormalize,
  fecFromNumbers,
  fecAdd,
  fecMul,
  fecDiv,
  fecAbs,
  fecMulReal,
} from '../math/floatexp.js';

import {
  bfFromFloatExp,
  bfToNumberFast,
  bfToFloatExp,
  bfComplexToFEC,
  bfRescale,
} from '../math/bigfixed.js';

const ESCAPE_R2 = 65536.0; // R = 256 for silky smooth escape coloring
const BLA_EPS = Math.pow(2, -23); // Strictly below float32 mantissa noise
const ZERO_EXP = -1000000;

/**
 * Convert a BigFixed complex pair (x, y) at precision P into normalized FloatExp2 { x, y, e }.
 * Fast path uses bfToNumberFast when |z| >= 2^-18 (still retains >= 34 bits > float32's 24 bits);
 * falls back to exact arbitrary-exponent bfComplexToFEC whenever |z| is tiny (e.g. near periodic dips!).
 */
function bfComplexToFastFEC(x, y, P) {
  const zxf = bfToNumberFast(x, P);
  const zyf = bfToNumberFast(y, P);
  if (Math.abs(zxf) >= 1e-5 || Math.abs(zyf) >= 1e-5) {
    return fecNormalize(zxf, zyf, 0);
  }
  if (x === 0n && y === 0n) {
    return { x: 0, y: 0, e: ZERO_EXP };
  }
  const exact = bfComplexToFEC(x, y, P);
  return exact.e <= ZERO_EXP ? { x: 0, y: 0, e: ZERO_EXP } : exact;
}

let activeJobId = 0;

// Fast cooperative yield channel so cancel/supersede messages interrupt long orbits cleanly
const yieldChannel = new MessageChannel();
let yieldResolve = null;
yieldChannel.port1.onmessage = () => {
  if (yieldResolve) {
    const r = yieldResolve;
    yieldResolve = null;
    r();
  }
};

function yieldToEventLoop() {
  return new Promise((resolve) => {
    yieldResolve = resolve;
    yieldChannel.port2.postMessage(null);
  });
}

/**
 * Detect a candidate period inside the viewport box around (cRe, cIm) using
 * ball-arithmetic (atom domain) tracking, then refine to an exact periodic nucleus
 * via arbitrary-precision Newton-Raphson: c_{k+1} = c_k - z_p(c_k) / dz_p(c_k).
 */
async function findNucleusNewtonRaphson(cRe, cIm, P, boxRadiusFE, maxSearchIter, jobId) {
  const shiftP = BigInt(P);
  const shiftPm1 = BigInt(P - 1);

  // Step 1: Atom-domain / box-ball scan along the center orbit to find lowest candidate period.
  // Scan up to 50,000 iterations so deep mini-brots (e.g. period 8,007 at 10^32+) are caught!
  let x = 0n;
  let y = 0n;
  let rBall = { m: 0, e: -1000000000 }; // Starts at 0 (z_0 = 0 is exact)
  let candidatePeriod = 0;

  const limit = Math.min(maxSearchIter, 50000);
  let lastYield = performance.now();

  for (let n = 1; n <= limit; n++) {
    // Update ball radius: r_n = 2*|z_{n-1}|*r_{n-1} + r_{n-1}^2 + r_box
    if (rBall.m === 0) {
      rBall = boxRadiusFE;
    } else {
      const zPrevFEC = bfComplexToFastFEC(x, y, P);
      const absZPrevFE = fecAbs(zPrevFEC);
      const lin = feScale(feMul(absZPrevFE, rBall), 2.0);
      const quad = feMul(rBall, rBall);
      rBall = feAdd(feAdd(lin, quad), boxRadiusFE);
    }

    // Update z_n = z_{n-1}^2 + c using 2-mul BigInt squaring
    const x2 = ((x + y) * (x - y)) >> shiftP;
    const y2 = (x * y) >> shiftPm1;
    x = x2 + cRe;
    y = y2 + cIm;

    const zFEC = bfComplexToFastFEC(x, y, P);
    if (zFEC.e >= 2) {
      const zx = bfToNumberFast(x, P);
      const zy = bfToNumberFast(y, P);
      if (zx * zx + zy * zy > 16.0) break;
    }

    // Check if 0 is inside the ball of radius rBall around z_n: |z_n| < rBall
    const absZFE = fecAbs(zFEC);
    if (n >= 2 && feLt(absZFE, rBall)) {
      candidatePeriod = n;
      break;
    }

    if ((n & 511) === 0 && performance.now() - lastYield > 16) {
      self.postMessage({
        type: 'progress',
        jobId,
        stage: 'newton',
        done: n,
        total: limit,
      });
      await yieldToEventLoop();
      if (jobId !== activeJobId) return null;
      lastYield = performance.now();
    }
  }

  if (candidatePeriod <= 0) {
    return null;
  }

  // Step 2: Newton-Raphson refinement in arbitrary precision for z_p(c) = 0
  // We compute z_k in BigFixed and dz_k/dc in FloatExp (converges quadratically: ~50 bits/step!).
  let ncRe = cRe;
  let ncIm = cIm;
  const maxNewtonSteps = Math.min(24, Math.ceil(P / 32) + 6);
  const maxDistFE = feScale(boxRadiusFE, 1.6);

  let converged = false;
  for (let step = 0; step < maxNewtonSteps; step++) {
    let zx = 0n;
    let zy = 0n;
    let dz = fecZero(); // dz_0 = 0

    for (let k = 0; k < candidatePeriod; k++) {
      // dz_{k+1} = 2 * z_k * dz_k + 1 (in exact FloatExp)
      if (k === 0) {
        dz = fecFromNumbers(1, 0);
      } else {
        const zf = bfComplexToFastFEC(zx, zy, P);
        const twoZDz = fecMulReal(fecMul(zf, dz), 2.0);
        dz = fecAdd(twoZDz, fecFromNumbers(1, 0));
      }

      // z_{k+1} = z_k^2 + c (2-mul BigInt squaring)
      const nx = ((zx + zy) * (zx - zy)) >> shiftP;
      const ny = (zx * zy) >> shiftPm1;
      zx = nx + ncRe;
      zy = ny + ncIm;

      // Bail out if Newton diverged
      const zxf = bfToNumberFast(zx, P);
      const zyf = bfToNumberFast(zy, P);
      if (zxf * zxf + zyf * zyf > 16.0) {
        return null;
      }
    }

    if (dz.e <= -500000000) return null;

    // deltaC = z_p / dz_p (in FloatExp)
    const zpFEC = bfComplexToFEC(zx, zy, P);
    const deltaC = fecDiv(zpFEC, dz);

    // Convert deltaC components to BigFixed and subtract
    const dReFE = feNormalize(deltaC.x, deltaC.e);
    const dImFE = feNormalize(deltaC.y, deltaC.e);
    const dRe = bfFromFloatExp(dReFE, P);
    const dIm = bfFromFloatExp(dImFE, P);

    ncRe -= dRe;
    ncIm -= dIm;

    // Check convergence: |deltaC| < 2^(-(P - 24))
    const absDelta = fecAbs(deltaC);
    if (absDelta.m === 0 || absDelta.e < -(P - 24)) {
      converged = true;
      break;
    }

    if (performance.now() - lastYield > 16) {
      await yieldToEventLoop();
      if (jobId !== activeJobId) return null;
      lastYield = performance.now();
    }
  }

  if (!converged) return null;

  // Verify the nucleus is close enough to viewport center so dcMax stays small
  const offRe = ncRe - cRe;
  const offIm = ncIm - cIm;
  const distFE = fecAbs(bfComplexToFEC(offRe, offIm, P));
  if (!feLt(distFE, maxDistFE)) {
    return null;
  }

  return {
    re: ncRe,
    im: ncIm,
    period: candidatePeriod,
  };
}

/**
 * Compute arbitrary-precision reference orbit Z_0, Z_1, ..., Z_M using 2-mul BigInt squaring.
 * Stores exact FloatExp2 quads [Zx_mant, Zy_mant, Z_exp, 0] in Float32Array for RGBA32F GPU texture,
 * preserving full 24-bit mantissa precision even when |Z_n| dips below 2^-52 or 2^-126 near periodic nuclei!
 */
async function computeReferenceOrbit(
  refRe,
  refIm,
  P,
  maxIter,
  knownPeriod,
  maxRefLen,
  jobId,
  startX = 0n,
  startY = 0n
) {
  const shiftP = BigInt(P);
  const shiftPm1 = BigInt(P - 1);

  // If we found an exact periodic nucleus of period p, Z_p ~ 0, so rebasing at m = p
  // is exact and we only need p iterations! Otherwise compute the full maxIter up to GPU maxRefLen
  // so non-periodic orbits never hit a premature O(1) rebase wall mid-orbit.
  const safeCap = Math.max(1024, maxRefLen || 10000000);
  const targetLen = Math.min(knownPeriod > 0 ? Math.min(maxIter, knownPeriod) : maxIter, safeCap);

  // +1 so Z[refLen] is always valid for rebasing check at m == refLen
  // 4 floats per orbit point: [xm, ym, exp, 0]
  const orbit = new Float32Array((targetLen + 1) * 4);
  let x = startX;
  let y = startY;
  const z0FEC = bfComplexToFastFEC(x, y, P);
  orbit[0] = z0FEC.x;
  orbit[1] = z0FEC.y;
  orbit[2] = z0FEC.e;
  orbit[3] = 0;

  let refLen = 0;
  let escaped = false;
  let lastYield = performance.now();

  for (let n = 1; n <= targetLen; n++) {
    // 2-multiply complex squaring in BigInt fixed-point:
    // Re(z^2) = (x + y)(x - y), Im(z^2) = 2xy
    const nx = ((x + y) * (x - y)) >> shiftP;
    const ny = (x * y) >> shiftPm1;
    x = nx + refRe;
    y = ny + refIm;

    const zFEC = bfComplexToFastFEC(x, y, P);
    const base = n * 4;
    orbit[base] = zFEC.x;
    orbit[base + 1] = zFEC.y;
    orbit[base + 2] = zFEC.e;
    orbit[base + 3] = 0;
    refLen = n;

    if (zFEC.e >= 7) {
      const s = Math.pow(2, zFEC.e);
      const zx = zFEC.x * s;
      const zy = zFEC.y * s;
      if (zx * zx + zy * zy > ESCAPE_R2) {
        escaped = true;
        break;
      }
    }

    if ((n & 1023) === 0 && performance.now() - lastYield > 16) {
      self.postMessage({
        type: 'progress',
        jobId,
        stage: 'orbit',
        done: n,
        total: targetLen,
      });
      await yieldToEventLoop();
      if (jobId !== activeJobId) return null;
      lastYield = performance.now();
    }
  }

  // Trim if escaped early
  const finalOrbit = refLen < targetLen ? orbit.slice(0, (refLen + 1) * 4) : orbit;
  return {
    orbit: finalOrbit,
    refLen,
    escaped,
  };
}

/**
 * Build Bilinear Approximation (BLA) binary tree for fast iteration skipping.
 * Levels k = 1..Kmax correspond to skip lengths L = 2^k at indices m = idx * 2^k.
 * Returns packed Float32Array (8 floats = 2 RGBA32F texels per BLA node):
 *   [Ax, Ay, Bx, By, Ae, Be, rMant, rExp]
 */
async function buildBLATree(orbit, refLen, dcMaxFE, jobId) {
  if (refLen < 4) {
    return {
      blaData: new Float32Array(8),
      levelOffsets: new Int32Array(24),
      levelCounts: new Int32Array(24),
      maxLevel: 0,
      nodeCount: 0,
      validNodes: 0,
    };
  }

  // Level 0 (temporary, skip = 1): A_m = 2*Z_m, B_m = 1, r_m = eps * |2*Z_m|
  // Use Float32Array for normalized mantissas to halve peak RAM at multi-million iteration depths.
  let prevLen = refLen;
  let prevAx = new Float32Array(prevLen);
  let prevAy = new Float32Array(prevLen);
  let prevAe = new Int32Array(prevLen);
  let prevBx = new Float32Array(prevLen);
  let prevBy = new Float32Array(prevLen);
  let prevBe = new Int32Array(prevLen);
  let prevRm = new Float32Array(prevLen);
  let prevRe = new Int32Array(prevLen);

  // m = 0 is ALWAYS invalid (Z_0 = 0 => never skip past critical point 0)
  prevRm[0] = 0;
  prevRe[0] = -1000000;

  for (let m = 1; m < prevLen; m++) {
    const base = m * 4;
    const zx = orbit[base];
    const zy = orbit[base + 1];
    const ze = orbit[base + 2];
    if (ze <= -500000 || (zx === 0 && zy === 0)) {
      prevRm[m] = 0;
      prevRe[m] = ZERO_EXP;
      continue;
    }
    // Invalidate BLA if |Z_m| > 2.0 (orbit escaping)
    if (ze >= 2 || (ze >= 0 && (zx * zx + zy * zy) * Math.pow(2, 2 * ze) > 4.0)) {
      prevRm[m] = 0;
      prevRe[m] = ZERO_EXP;
      continue;
    }
    // A_m = 2 * Z_m (exact FloatExp2: mantissa unchanged, exponent + 1!)
    prevAx[m] = zx;
    prevAy[m] = zy;
    prevAe[m] = ze + 1;
    prevBx[m] = 1.0;
    prevBy[m] = 0.0;
    prevBe[m] = 0;

    // r_m = BLA_EPS * |2 * Z_m|
    const absA = feNormalize(Math.hypot(zx, zy), ze + 1);
    const rad = feMul(feFromNumber(BLA_EPS), absA);
    prevRm[m] = rad.m;
    prevRe[m] = rad.e;
  }

  const levelOffsets = new Int32Array(24);
  const levelCounts = new Int32Array(24);
  const levelArrays = [];
  let totalNodes = 0;
  let validNodes = 0;
  let maxLevel = 0;
  let lastYield = performance.now();

  for (let k = 1; k < 23; k++) {
    const curLen = prevLen >> 1;
    if (curLen <= 0) break;

    const curAx = new Float32Array(curLen);
    const curAy = new Float32Array(curLen);
    const curAe = new Int32Array(curLen);
    const curBx = new Float32Array(curLen);
    const curBy = new Float32Array(curLen);
    const curBe = new Int32Array(curLen);
    const curRm = new Float32Array(curLen);
    const curRe = new Int32Array(curLen);

    const packed = new Float32Array(curLen * 8);
    let levelValid = 0;

    for (let i = 0; i < curLen; i++) {
      const i1 = i * 2;
      const i2 = i1 + 1;
      const r1m = prevRm[i1];
      const r2m = prevRm[i2];

      if (r1m <= 0 || r2m <= 0) {
        curRm[i] = 0;
        curRe[i] = -1000000;
        packed[i * 8 + 6] = 0;
        packed[i * 8 + 7] = -1000000;
        continue;
      }

      const A1 = { x: prevAx[i1], y: prevAy[i1], e: prevAe[i1] };
      const B1 = { x: prevBx[i1], y: prevBy[i1], e: prevBe[i1] };
      const A2 = { x: prevAx[i2], y: prevAy[i2], e: prevAe[i2] };
      const B2 = { x: prevBx[i2], y: prevBy[i2], e: prevBe[i2] };
      const r1 = { m: r1m, e: prevRe[i1] };
      const r2 = { m: r2m, e: prevRe[i2] };

      // Validity check: |A1|*r + |B1|*dcMax < r2 => r < (r2 - |B1|*dcMax) / |A1|
      const absB1 = fecAbs(B1);
      const b1Dc = feMul(absB1, dcMaxFE);
      if (!feLt(b1Dc, r2)) {
        curRm[i] = 0;
        curRe[i] = -1000000;
        packed[i * 8 + 6] = 0;
        packed[i * 8 + 7] = -1000000;
        continue;
      }

      const absA1 = fecAbs(A1);
      if (absA1.m <= 0) {
        curRm[i] = 0;
        curRe[i] = -1000000;
        packed[i * 8 + 6] = 0;
        packed[i * 8 + 7] = -1000000;
        continue;
      }

      const rem = feSub(r2, b1Dc);
      const rBound = feDiv(rem, absA1);
      const r = feMin(r1, rBound);

      if (r.m <= 0) {
        curRm[i] = 0;
        curRe[i] = -1000000;
        packed[i * 8 + 6] = 0;
        packed[i * 8 + 7] = -1000000;
        continue;
      }

      // Merged coefficients: A = A2 * A1, B = A2 * B1 + B2
      const A = fecMul(A2, A1);
      const B = fecAdd(fecMul(A2, B1), B2);

      curAx[i] = A.x;
      curAy[i] = A.y;
      curAe[i] = A.e;
      curBx[i] = B.x;
      curBy[i] = B.y;
      curBe[i] = B.e;
      curRm[i] = r.m;
      curRe[i] = r.e;

      const base = i * 8;
      packed[base + 0] = A.x;
      packed[base + 1] = A.y;
      packed[base + 2] = B.x;
      packed[base + 3] = B.y;
      packed[base + 4] = A.e;
      packed[base + 5] = B.e;
      packed[base + 6] = r.m;
      packed[base + 7] = r.e;
      levelValid++;
    }

    if (levelValid === 0) {
      // Higher levels cannot have any valid nodes once a level has none
      break;
    }

    levelOffsets[k] = totalNodes;
    levelCounts[k] = curLen;
    levelArrays.push(packed);
    totalNodes += curLen;
    validNodes += levelValid;
    maxLevel = k;

    prevLen = curLen;
    prevAx = curAx;
    prevAy = curAy;
    prevAe = curAe;
    prevBx = curBx;
    prevBy = curBy;
    prevBe = curBe;
    prevRm = curRm;
    prevRe = curRe;

    if (performance.now() - lastYield > 16) {
      await yieldToEventLoop();
      if (jobId !== activeJobId) return null;
      lastYield = performance.now();
    }
  }

  const blaData = new Float32Array(Math.max(1, totalNodes) * 8);
  let writeOffset = 0;
  for (const arr of levelArrays) {
    blaData.set(arr, writeOffset);
    writeOffset += arr.length;
  }

  return {
    blaData,
    levelOffsets,
    levelCounts,
    maxLevel,
    nodeCount: totalNodes,
    validNodes,
  };
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'cancel') {
    activeJobId = msg.jobId || activeJobId + 1;
    return;
  }
  if (msg.type !== 'compute') return;

  const {
    jobId,
    centerRe,
    centerIm,
    precision,
    maxIter,
    maxRefLen,
    boxRadiusFE,
    useNewton,
    useBLA,
    juliaMode,
    juliaCenterRe,
    juliaCenterIm,
    juliaPrecision,
    useOriginRef,
  } = msg;

  activeJobId = jobId;
  const tStart = performance.now();

  // ---- JULIA PERTURBATION PATH ----
  if (juliaMode) {
    const P = Math.max(precision, juliaPrecision || precision);
    const cRe = bfRescale(centerRe, precision, P);
    const cIm = bfRescale(centerIm, precision, P);
    const jRe = bfRescale(juliaCenterRe, juliaPrecision || precision, P);
    const jIm = bfRescale(juliaCenterIm, juliaPrecision || precision, P);

    const tOrbit = performance.now();
    const isOrigin = Boolean(useOriginRef) || (jRe === 0n && jIm === 0n);

    let finalOrbit;
    let refLen;
    let refEscaped;
    let rebaseIdx = 0;
    let rebaseLen = 0;
    let offsetReFE;
    let offsetImFE;

    if (isOrigin) {
      const orbitRes = await computeReferenceOrbit(
        cRe,
        cIm,
        P,
        maxIter,
        0,
        maxRefLen,
        jobId,
        0n,
        0n
      );
      if (!orbitRes || jobId !== activeJobId) return;
      finalOrbit = orbitRes.orbit;
      refLen = orbitRes.refLen;
      refEscaped = orbitRes.escaped;
      rebaseIdx = 0;
      rebaseLen = refLen;
      offsetReFE = bfToFloatExp(jRe, P);
      offsetImFE = bfToFloatExp(jIm, P);
    } else {
      // Deep off-origin Julia zoom: primary orbit starts at z_center, and we append the
      // critical orbit (W_0 = 0) at rebaseIdx for exact Zhuoran rebasing near 0!
      const halfCap = Math.max(1024, Math.floor((maxRefLen || 10000000) * 0.5) - 4);
      const orbitRes = await computeReferenceOrbit(
        cRe,
        cIm,
        P,
        maxIter,
        0,
        halfCap,
        jobId,
        jRe,
        jIm
      );
      if (!orbitRes || jobId !== activeJobId) return;

      const critCap = Math.max(1024, (maxRefLen || 10000000) - orbitRes.refLen - 4);
      const critRes = await computeReferenceOrbit(
        cRe,
        cIm,
        P,
        maxIter,
        0,
        critCap,
        jobId,
        0n,
        0n
      );
      if (!critRes || jobId !== activeJobId) return;

      refLen = orbitRes.refLen;
      refEscaped = orbitRes.escaped;
      rebaseIdx = refLen + 1;
      rebaseLen = rebaseIdx + critRes.refLen;

      finalOrbit = new Float32Array((rebaseLen + 1) * 4);
      finalOrbit.set(orbitRes.orbit.subarray(0, (refLen + 1) * 4), 0);
      finalOrbit.set(critRes.orbit.subarray(0, (critRes.refLen + 1) * 4), rebaseIdx * 4);

      offsetReFE = { m: 0, e: -1000000000 };
      offsetImFE = { m: 0, e: -1000000000 };
    }
    const orbitMs = performance.now() - tOrbit;

    // Build BLA tree on 0..refLen with dcMax = 0 (since delta_c == 0 in Julia sets!)
    let blaRes = {
      blaData: new Float32Array(8),
      levelOffsets: new Int32Array(24),
      levelCounts: new Int32Array(24),
      maxLevel: 0,
      nodeCount: 0,
      validNodes: 0,
    };
    let blaMs = 0;
    if (useBLA && refLen >= 4) {
      const tBla = performance.now();
      const zeroDC = { m: 0, e: -1000000000 };
      const built = await buildBLATree(finalOrbit, refLen, zeroDC, jobId);
      if (!built || jobId !== activeJobId) return;
      blaRes = built;
      blaMs = performance.now() - tBla;
    }

    const totalMs = performance.now() - tStart;
    self.postMessage(
      {
        type: 'result',
        jobId,
        orbit: finalOrbit,
        refLen,
        totalOrbitPoints: rebaseLen + 1,
        rebaseIdx,
        rebaseLen,
        refEscaped,
        foundPeriod: 0,
        offsetReFE,
        offsetImFE,
        blaData: blaRes.blaData,
        blaOffsets: blaRes.levelOffsets,
        blaCounts: blaRes.levelCounts,
        blaMaxLevel: blaRes.maxLevel,
        blaNodeCount: blaRes.nodeCount,
        blaValidNodes: blaRes.validNodes,
        timings: {
          newtonMs: 0,
          orbitMs,
          blaMs,
          totalMs,
        },
      },
      [
        finalOrbit.buffer,
        blaRes.blaData.buffer,
        blaRes.levelOffsets.buffer,
        blaRes.levelCounts.buffer,
      ]
    );
    return;
  }

  let refRe = centerRe;
  let refIm = centerIm;
  let foundPeriod = 0;
  let newtonMs = 0;

  if (useNewton) {
    const tN = performance.now();
    const nuc = await findNucleusNewtonRaphson(
      centerRe,
      centerIm,
      precision,
      boxRadiusFE,
      maxIter,
      jobId
    );
    if (jobId !== activeJobId) return;
    newtonMs = performance.now() - tN;
    if (nuc) {
      refRe = nuc.re;
      refIm = nuc.im;
      foundPeriod = nuc.period;
    }
  }

  // Offset from reference point to viewport center: center - ref (exact in BigFixed!)
  const offsetReFE = bfToFloatExp(centerRe - refRe, precision);
  const offsetImFE = bfToFloatExp(centerIm - refIm, precision);
  const refOffsetFEC = bfComplexToFEC(centerRe - refRe, centerIm - refIm, precision);

  // Max |dc| across viewport = |center - ref| + 1.05 * boxRadius
  const dcMaxFE = feAdd(fecAbs(refOffsetFEC), feScale(boxRadiusFE, 1.05));

  // Compute arbitrary-precision reference orbit
  const tOrbit = performance.now();
  const orbitRes = await computeReferenceOrbit(
    refRe,
    refIm,
    precision,
    maxIter,
    foundPeriod,
    maxRefLen,
    jobId
  );
  if (!orbitRes || jobId !== activeJobId) return;
  const orbitMs = performance.now() - tOrbit;

  // Build BLA tree
  let blaRes = {
    blaData: new Float32Array(8),
    levelOffsets: new Int32Array(24),
    levelCounts: new Int32Array(24),
    maxLevel: 0,
    nodeCount: 0,
    validNodes: 0,
  };
  let blaMs = 0;
  if (useBLA && orbitRes.refLen >= 4) {
    const tBla = performance.now();
    const built = await buildBLATree(orbitRes.orbit, orbitRes.refLen, dcMaxFE, jobId);
    if (!built || jobId !== activeJobId) return;
    blaRes = built;
    blaMs = performance.now() - tBla;
  }

  const totalMs = performance.now() - tStart;

  // Transfer typed arrays with zero-copy transferables
  self.postMessage(
    {
      type: 'result',
      jobId,
      orbit: orbitRes.orbit,
      refLen: orbitRes.refLen,
      totalOrbitPoints: orbitRes.refLen + 1,
      rebaseIdx: 0,
      rebaseLen: orbitRes.refLen,
      refEscaped: orbitRes.escaped,
      foundPeriod,
      offsetReFE,
      offsetImFE,
      blaData: blaRes.blaData,
      blaOffsets: blaRes.levelOffsets,
      blaCounts: blaRes.levelCounts,
      blaMaxLevel: blaRes.maxLevel,
      blaNodeCount: blaRes.nodeCount,
      blaValidNodes: blaRes.validNodes,
      timings: {
        newtonMs,
        orbitMs,
        blaMs,
        totalMs,
      },
    },
    [
      orbitRes.orbit.buffer,
      blaRes.blaData.buffer,
      blaRes.levelOffsets.buffer,
      blaRes.levelCounts.buffer,
    ]
  );
};
