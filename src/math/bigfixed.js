// Arbitrary-precision fixed-point arithmetic backed by native JS BigInt.
// A value `v` at precision `P` (bits) represents the real number `v * 2^(-P)`.

import { feFromNumber, feNormalize, fecFromFE } from './floatexp.js';

const POW2_52 = 4503599627370496; // 2^52
const INV_POW2_52 = 1 / POW2_52;

/**
 * Compute required fractional bit precision for a given viewport scale (FloatExp).
 * Guarantees plenty of guard bits for reference orbits, Newton-Raphson, and panning.
 */
export function requiredPrecisionBits(scaleFE) {
  // scaleFE ~ 4 / zoom -> -scaleFE.e is roughly log2(zoom) - 2
  const zoomBits = Math.max(0, -scaleFE.e + 2);
  // Add 96 guard bits and round up to a multiple of 32
  const bits = Math.max(96, Math.ceil((zoomBits + 96) / 32) * 32);
  return bits;
}

/**
 * Convert a JS Number to BigInt fixed-point at precision P.
 */
export function bfFromNumber(x, P) {
  if (x === 0 || !Number.isFinite(x)) return 0n;
  const fe = feFromNumber(x);
  // x = fe.m * 2^fe.e, where |fe.m| in [1, 2)
  // Multiply fe.m by 2^52 to get exact integer significand
  const sig = BigInt(Math.round(fe.m * POW2_52));
  const shift = fe.e + P - 52;
  if (shift >= 0) {
    return sig << BigInt(shift);
  } else {
    return sig >> BigInt(-shift);
  }
}

/**
 * Convert a FloatExp { m, e } to BigInt fixed-point at precision P.
 */
export function bfFromFloatExp(fe, P) {
  if (fe.m === 0) return 0n;
  const sig = BigInt(Math.round(fe.m * POW2_52));
  const shift = fe.e + P - 52;
  if (shift >= 0) {
    return sig << BigInt(shift);
  } else {
    return sig >> BigInt(-shift);
  }
}

/**
 * Rescale a BigInt fixed-point value from precision oldP to newP.
 */
export function bfRescale(val, oldP, newP) {
  if (oldP === newP || val === 0n) return val;
  if (newP > oldP) {
    return val << BigInt(newP - oldP);
  } else {
    return val >> BigInt(oldP - newP);
  }
}

/**
 * Fast conversion of an O(1) BigInt fixed-point value to JS float64.
 * Assumes |val * 2^(-P)| < 2^500 (always true for Mandelbrot Z_n inside escape radius).
 */
export function bfToNumberFast(val, P) {
  if (val === 0n) return 0;
  if (P >= 52) {
    return Number(val >> BigInt(P - 52)) * INV_POW2_52;
  }
  return Number(val) * Math.pow(2, -P);
}

/**
 * Convert arbitrary BigInt fixed-point value at precision P to FloatExp { m, e }.
 * Exact to 53 bits of significand regardless of magnitude.
 */
export function bfToFloatExp(val, P) {
  if (val === 0n) return { m: 0, e: -1000000000 };
  const neg = val < 0n;
  const absVal = neg ? -val : val;
  const bitLen = bigIntBitLength(absVal);
  // Extract top 53 bits
  let sig;
  let shift;
  if (bitLen > 53) {
    shift = bitLen - 53;
    sig = Number(absVal >> BigInt(shift));
  } else {
    shift = 0;
    sig = Number(absVal);
  }
  const signedSig = neg ? -sig : sig;
  return feNormalize(signedSig, shift - P);
}

/**
 * Convert two BigInt fixed-point coordinates (re, im) to Complex FloatExp.
 */
export function bfComplexToFEC(re, im, P) {
  return fecFromFE(bfToFloatExp(re, P), bfToFloatExp(im, P));
}

/**
 * Fast bit-length of positive BigInt using hex string length.
 */
export function bigIntBitLength(n) {
  if (n <= 0n) return 0;
  const hex = n.toString(16);
  const firstNibble = parseInt(hex[0], 16);
  const topBits = firstNibble >= 8 ? 4 : firstNibble >= 4 ? 3 : firstNibble >= 2 ? 2 : 1;
  return (hex.length - 1) * 4 + topBits;
}

/**
 * Parse a decimal string (including scientific notation like "-1.74995768370609350360221450607069970727110579726252077930242837820286008082972804887218672784431700831100544507655659531379747541999999995")
 * into BigInt fixed-point at precision P.
 */
export function bfFromDecimal(str, P) {
  let s = str.trim();
  if (!s) return 0n;

  let neg = false;
  if (s[0] === '-') {
    neg = true;
    s = s.slice(1);
  } else if (s[0] === '+') {
    s = s.slice(1);
  }

  let exp10 = 0;
  const eIdx = s.search(/[eE]/);
  if (eIdx !== -1) {
    exp10 = parseInt(s.slice(eIdx + 1), 10) || 0;
    s = s.slice(0, eIdx);
  }

  const dotIdx = s.indexOf('.');
  let digits;
  if (dotIdx !== -1) {
    const fracLen = s.length - dotIdx - 1;
    exp10 -= fracLen;
    digits = s.slice(0, dotIdx) + s.slice(dotIdx + 1);
  } else {
    digits = s;
  }

  // Strip leading zeros and non-digits
  digits = digits.replace(/[^0-9]/g, '').replace(/^0+/, '');
  if (!digits) return 0n;

  const num = BigInt(digits);
  const shiftP = BigInt(P);
  let res;
  if (exp10 >= 0) {
    res = (num * (10n ** BigInt(exp10))) << shiftP;
  } else {
    const denom = 10n ** BigInt(-exp10);
    // Round to nearest
    res = ((num << shiftP) + (denom >> 1n)) / denom;
  }
  return neg ? -res : res;
}

/**
 * Format a BigInt fixed-point value at precision P to a decimal string with `fracDigits` digits after the decimal point.
 */
export function bfToDecimal(val, P, fracDigits = 20) {
  if (val === 0n) return '0';
  const neg = val < 0n;
  const absVal = neg ? -val : val;
  const shiftP = BigInt(P);
  const intPart = absVal >> shiftP;
  const mask = (1n << shiftP) - 1n;
  const fracPart = absVal & mask;

  if (fracDigits <= 0) {
    return (neg ? '-' : '') + intPart.toString();
  }

  const scale10 = 10n ** BigInt(fracDigits);
  const scaledFrac = ((fracPart * scale10) + (1n << (shiftP - 1n))) >> shiftP;

  let finalInt = intPart;
  let finalFrac = scaledFrac;
  if (finalFrac >= scale10) {
    finalInt += 1n;
    finalFrac -= scale10;
  }

  let fracStr = finalFrac.toString().padStart(fracDigits, '0');
  // Trim trailing zeros, keeping at least 1 digit if non-integer
  fracStr = fracStr.replace(/0+$/, '');
  const sign = neg ? '-' : '';
  return fracStr.length > 0 ? `${sign}${finalInt}.${fracStr}` : `${sign}${finalInt}`;
}

/**
 * Multiply two BigInt fixed-point values at precision P.
 */
export function bfMul(a, b, P) {
  return (a * b) >> BigInt(P);
}

/**
 * Complex multiplication (a + bi)(c + di) using 3-multiply Gauss/Karatsuba formula in BigInt fixed-point.
 */
export function bfComplexMul(ar, ai, br, bi, P) {
  const shiftP = BigInt(P);
  const k1 = (ar * (br + bi)) >> shiftP;
  const k2 = (bi * (ar + ai)) >> shiftP;
  const k3 = (br * (ai - ar)) >> shiftP;
  return [k1 - k2, k1 + k3];
}
