// Extended-range floating-point (mantissa * 2^exp) for arbitrary zoom depth on CPU.
// Mantissa is kept normalized in [1, 2) (or 0 with exp = -1e9).

const LOG10_2 = Math.LOG10E * Math.LN2;
const ZERO_EXP = -1000000000;

const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u32View = new Uint32Array(_f64Buf);

/**
 * Extract IEEE-754 base-2 exponent and normalized mantissa in [1, 2) (with sign).
 */
export function feFromNumber(x) {
  if (x === 0 || !Number.isFinite(x)) {
    return { m: 0, e: ZERO_EXP };
  }
  const sign = x < 0 ? -1 : 1;
  const ax = sign < 0 ? -x : x;
  _f64View[0] = ax;
  // Little-endian: high 32 bits are at index 1
  const hi = _u32View[1];
  let exp = ((hi >>> 20) & 0x7ff) - 1023;
  if (exp === -1023) {
    // Subnormal: scale up by 2^54
    _f64View[0] = ax * 18014398509481984;
    const hi2 = _u32View[1];
    exp = ((hi2 >>> 20) & 0x7ff) - 1023 - 54;
    _u32View[1] = (hi2 & 0x000fffff) | 0x3ff00000;
    return { m: sign * _f64View[0], e: exp };
  }
  _u32View[1] = (hi & 0x000fffff) | 0x3ff00000;
  return { m: sign * _f64View[0], e: exp };
}

export function feNormalize(m, e) {
  if (m === 0 || !Number.isFinite(m) || e <= ZERO_EXP / 2) {
    return { m: 0, e: ZERO_EXP };
  }
  const f = feFromNumber(m);
  return { m: f.m, e: f.e + e };
}

export function feFromPow10(log10Val) {
  const log2Val = log10Val / LOG10_2;
  const e = Math.floor(log2Val);
  const m = Math.pow(2, log2Val - e);
  return feNormalize(m, e);
}

export function feToNumber(a) {
  if (a.m === 0 || a.e < -1074) return 0;
  if (a.e > 1023) return a.m > 0 ? Infinity : -Infinity;
  return a.m * Math.pow(2, a.e);
}

export function feLog10(a) {
  if (a.m === 0) return -Infinity;
  return Math.log10(Math.abs(a.m)) + a.e * LOG10_2;
}

export function feMul(a, b) {
  if (a.m === 0 || b.m === 0) return { m: 0, e: ZERO_EXP };
  return feNormalize(a.m * b.m, a.e + b.e);
}

export function feDiv(a, b) {
  if (a.m === 0) return { m: 0, e: ZERO_EXP };
  return feNormalize(a.m / b.m, a.e - b.e);
}

export function feScale(a, s) {
  if (a.m === 0 || s === 0) return { m: 0, e: ZERO_EXP };
  return feNormalize(a.m * s, a.e);
}

export function feAdd(a, b) {
  if (a.m === 0) return { m: b.m, e: b.e };
  if (b.m === 0) return { m: a.m, e: a.e };
  let hi = a;
  let lo = b;
  if (b.e > a.e) {
    hi = b;
    lo = a;
  }
  const diff = lo.e - hi.e; // <= 0
  if (diff < -55) return { m: hi.m, e: hi.e };
  return feNormalize(hi.m + lo.m * Math.pow(2, diff), hi.e);
}

export function feSub(a, b) {
  return feAdd(a, { m: -b.m, e: b.e });
}

export function feMin(a, b) {
  return feLt(a, b) ? a : b;
}

export function feMax(a, b) {
  return feLt(a, b) ? b : a;
}

export function feLt(a, b) {
  if (a.m === 0 && b.m === 0) return false;
  if (a.m <= 0 && b.m > 0) return true;
  if (a.m >= 0 && b.m < 0) return false;
  if (a.m === 0) return b.m > 0;
  if (b.m === 0) return a.m < 0;
  if (a.m > 0) {
    if (a.e !== b.e) return a.e < b.e;
    return a.m < b.m;
  } else {
    if (a.e !== b.e) return a.e > b.e;
    return a.m < b.m;
  }
}

export function feAbs(a) {
  return { m: Math.abs(a.m), e: a.e };
}

export function feSqrt(a) {
  if (a.m <= 0) return { m: 0, e: ZERO_EXP };
  let m = a.m;
  let e = a.e;
  if ((e & 1) !== 0) {
    m *= 2;
    e -= 1;
  }
  return feNormalize(Math.sqrt(m), e >> 1);
}

// ============================================================================
// Complex FloatExp: (x, y) sharing a single exponent e, normalized so
// max(|x|, |y|) in [1, 2), or (0, 0, ZERO_EXP).
// ============================================================================

export function fecZero() {
  return { x: 0, y: 0, e: ZERO_EXP };
}

export function fecNormalize(x, y, e) {
  const m = Math.max(Math.abs(x), Math.abs(y));
  if (m === 0 || !Number.isFinite(m) || e <= ZERO_EXP / 2) {
    return { x: 0, y: 0, e: ZERO_EXP };
  }
  const f = feFromNumber(m);
  const shift = f.e;
  if (shift === 0) return { x, y, e };
  const inv = Math.pow(2, -shift);
  return { x: x * inv, y: y * inv, e: e + shift };
}

export function fecFromNumbers(x, y) {
  return fecNormalize(x, y, 0);
}

export function fecFromFE(feX, feY) {
  if (feX.m === 0 && feY.m === 0) return fecZero();
  if (feX.m === 0) return fecNormalize(0, feY.m, feY.e);
  if (feY.m === 0) return fecNormalize(feX.m, 0, feX.e);
  const maxE = Math.max(feX.e, feY.e);
  const dx = feX.e - maxE;
  const dy = feY.e - maxE;
  const x = dx < -55 ? 0 : feX.m * Math.pow(2, dx);
  const y = dy < -55 ? 0 : feY.m * Math.pow(2, dy);
  return fecNormalize(x, y, maxE);
}

export function fecAdd(a, b) {
  if (a.e <= ZERO_EXP / 2) return b;
  if (b.e <= ZERO_EXP / 2) return a;
  let hi = a;
  let lo = b;
  if (b.e > a.e) {
    hi = b;
    lo = a;
  }
  const diff = lo.e - hi.e;
  if (diff < -55) return hi;
  const s = Math.pow(2, diff);
  return fecNormalize(hi.x + lo.x * s, hi.y + lo.y * s, hi.e);
}

export function fecSub(a, b) {
  return fecAdd(a, { x: -b.x, y: -b.y, e: b.e });
}

export function fecMul(a, b) {
  if (a.e <= ZERO_EXP / 2 || b.e <= ZERO_EXP / 2) return fecZero();
  // 3-multiply Gauss complex multiplication:
  // k1 = a.x * (b.x + b.y), k2 = b.y * (a.x + a.y), k3 = b.x * (a.y - a.x)
  // re = k1 - k2, im = k1 + k3
  // Note: standard 4-mul is also very fast in JS float64; let's keep exact precision:
  const re = a.x * b.x - a.y * b.y;
  const im = a.x * b.y + a.y * b.x;
  return fecNormalize(re, im, a.e + b.e);
}

export function fecDiv(a, b) {
  if (a.e <= ZERO_EXP / 2) return fecZero();
  const denom = b.x * b.x + b.y * b.y;
  if (denom === 0) return fecZero();
  const re = (a.x * b.x + a.y * b.y) / denom;
  const im = (a.y * b.x - a.x * b.y) / denom;
  return fecNormalize(re, im, a.e - b.e);
}

export function fecAbs(a) {
  if (a.e <= ZERO_EXP / 2) return { m: 0, e: ZERO_EXP };
  return feNormalize(Math.hypot(a.x, a.y), a.e);
}

export function fecMulReal(a, scalar) {
  if (a.e <= ZERO_EXP / 2 || scalar === 0) return fecZero();
  return fecNormalize(a.x * scalar, a.y * scalar, a.e);
}

/**
 * Format zoom factor (FloatExp) as human-readable scientific string, e.g. "1.42 × 10⁴²" or "12,450×".
 */
export function formatZoom(zoomFE) {
  const log10 = feLog10(zoomFE);
  if (!Number.isFinite(log10) || log10 < 0) {
    const v = feToNumber(zoomFE);
    return `${v.toFixed(2)}×`;
  }
  if (log10 < 5) {
    const v = feToNumber(zoomFE);
    if (v < 100) return `${v.toFixed(2)}×`;
    return `${Math.round(v).toLocaleString()}×`;
  }
  let exp = Math.floor(log10);
  let mant = Math.pow(10, log10 - exp);
  if (mant >= 9.995) {
    mant = 1.0;
    exp += 1;
  }
  return `${mant.toFixed(2)} × 10^${exp}`;
}
