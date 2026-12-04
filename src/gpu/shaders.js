// WebGL2 GLSL ES 3.00 Shaders for:
// 1. Fullscreen quad vertex shader
// 2. Direct GPU compute shader (cardioid/bulb bailout + 3-mul squaring + Brent periodicity)
// 3. Perturbation compute shader (FloatExp2 arbitrary exponent + Zhuoran rebasing + BLA binary tree skipping)
// 4. Cache reprojection / pan-reuse shader (copies already-computed pixels across viewport shifts)
// 5. Display shader (hierarchical Bayer progressive fallback + cached viewport backdrop + gradient + 3D relief lighting)
// 6. SSAA accumulation shader (progressive multi-sample RGB blending)

export const FULLSCREEN_VS = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](
  vec2(-1.0, -1.0),
  vec2( 3.0, -1.0),
  vec2(-1.0,  3.0)
);
void main() {
  gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}
`;

// ============================================================================
// Direct Shallow-Zoom Compute Shader (Float32 + Cardioid/Bulb + Brent Cycle)
// ============================================================================
export const DIRECT_COMPUTE_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uStateA;
uniform highp isampler2D uStateB;
uniform sampler2D uResult;

uniform ivec2 uScreenSize;
uniform ivec2 uTileSize;
uniform int uTileMode;     // 0 = Bayer 8x8 atlas, 1 = Contiguous tile-batch
uniform ivec2 uTileOrigin; // Screen pixel origin of current batch tile (when uTileMode == 1)
uniform vec2 uCenter;      // Complex center (re, im)
uniform float uPixelStep;  // Complex units per pixel
uniform vec2 uJitter;      // Subpixel AA jitter in [-0.5, 0.5]
uniform int uJuliaMode;    // 0 = Mandelbrot, 1 = Julia
uniform vec2 uJuliaC;      // Parameter c for Julia mode
uniform int uMaxIter;
uniform int uBatchIters;

layout(location = 0) out vec4 outStateA;
layout(location = 1) out ivec4 outStateB;
layout(location = 2) out vec4 outResult;

void main() {
  ivec2 aCoord = ivec2(gl_FragCoord.xy);
  vec4 stA = texelFetch(uStateA, aCoord, 0);
  ivec4 stB = texelFetch(uStateB, aCoord, 0);
  vec4 res = texelFetch(uResult, aCoord, 0);

  int status = stB.w;
  // Status: 0 = uninit, 1 = active, 2 = escaped, 3 = interior, 4 = maxed
  if (status == 2 || status == 3) {
    outStateA = stA;
    outStateB = stB;
    outResult = res;
    return;
  }
  if (status == 4 && stB.z >= uMaxIter) {
    outStateA = stA;
    outStateB = stB;
    outResult = res;
    return;
  }

  int px, py;
  if (uTileMode != 0) {
    px = uTileOrigin.x + aCoord.x;
    py = uTileOrigin.y + aCoord.y;
  } else {
    // Inverse Bayer atlas mapping: (ax, ay) -> screen (px, py)
    int ox = aCoord.x / uTileSize.x;
    int oy = aCoord.y / uTileSize.y;
    int tx = aCoord.x - ox * uTileSize.x;
    int ty = aCoord.y - oy * uTileSize.y;
    px = (tx << 3) | ox;
    py = (ty << 3) | oy;
  }

  if (px >= uScreenSize.x || py >= uScreenSize.y) {
    outStateA = stA;
    outStateB = ivec4(0, 0, 0, 3);
    outResult = vec4(-1.0, 1.0, 0.0, 0.0);
    return;
  }

  vec2 pCoord = uCenter + vec2(
    (float(px) + 0.5 + uJitter.x - 0.5 * float(uScreenSize.x)) * uPixelStep,
    (float(py) + 0.5 + uJitter.y - 0.5 * float(uScreenSize.y)) * uPixelStep
  );
  vec2 c = (uJuliaMode != 0) ? uJuliaC : pCoord;

  float zx, zy, oxz, oyz;
  int periodLimit, periodStep, iter;

  if (status == 0) {
    if (uJuliaMode == 0) {
      // Analytical cardioid & period-2 bulb interior check (0-iteration bailout for Mandelbrot!)
      float q = (c.x - 0.25) * (c.x - 0.25) + c.y * c.y;
      if (q * (q + (c.x - 0.25)) <= 0.25 * c.y * c.y) {
        outStateA = vec4(0.0);
        outStateB = ivec4(0, 0, uMaxIter, 3);
        outResult = vec4(-1.0, 1.0, 0.0, 0.0);
        return;
      }
      float b = (c.x + 1.0) * (c.x + 1.0) + c.y * c.y;
      if (b <= 0.0625) {
        outStateA = vec4(0.0);
        outStateB = ivec4(0, 0, uMaxIter, 3);
        outResult = vec4(-1.0, 1.0, 0.0, 0.0);
        return;
      }
      zx = 0.0;
      zy = 0.0;
    } else {
      zx = pCoord.x;
      zy = pCoord.y;
    }
    oxz = zx;
    oyz = zy;
    periodLimit = 8;
    periodStep = 0;
    iter = 0;
    status = 1;
  } else {
    zx = stA.x;
    zy = stA.y;
    oxz = stA.z;
    oyz = stA.w;
    periodLimit = stB.x;
    periodStep = stB.y;
    iter = stB.z;
    status = 1;
  }

  int targetIter = min(uMaxIter, iter + uBatchIters);
  float smoothVal = -1.0;

  while (iter < targetIter) {
    // 3-multiply complex squaring (x2, y2, xy) yielding |z|^2 for free
    float x2 = zx * zx;
    float y2 = zy * zy;
    float r2 = x2 + y2;
    if (r2 > 65536.0) {
      smoothVal = float(iter) + 1.0 - log2(0.5 * log2(max(r2, 4.0)));
      status = 2;
      break;
    }
    zy = 2.0 * zx * zy + c.y;
    zx = x2 - y2 + c.x;
    iter++;

    // Brent's periodicity / cycle detection for fast interior bailout
    float dx = zx - oxz;
    float dy = zy - oyz;
    if (dx * dx + dy * dy < 1e-13) {
      status = 3;
      smoothVal = -1.0;
      break;
    }
    periodStep++;
    if (periodStep >= periodLimit) {
      periodStep = 0;
      periodLimit = min(periodLimit << 1, 2048);
      oxz = zx;
      oyz = zy;
    }
  }

  if (status == 1 && iter >= uMaxIter) {
    status = 4; // Maxed out (can resume if maxIter is increased)
    smoothVal = -1.0;
  }

  outStateA = vec4(zx, zy, oxz, oyz);
  outStateB = ivec4(periodLimit, periodStep, iter, status);
  outResult = (status >= 2) ? vec4(smoothVal, 1.0, 0.0, 0.0) : res;
}
`;

// ============================================================================
// Arbitrary-Precision Perturbation Compute Shader
// FloatExp2 + Zhuoran Rebasing + BLA Binary Tree Iteration Skipping
// ============================================================================
export const PERTURB_COMPUTE_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uStateA;
uniform highp isampler2D uStateB;
uniform sampler2D uResult;

uniform sampler2D uOrbitTex;   // RGBA32F, width 4096: Z_m as FloatExp2 (xm, ym, exp, 0)
uniform sampler2D uBlaTex;     // RGBA32F, width 4096 (2 texels per node = 2048 nodes/row)
uniform int uRefLen;
uniform int uJuliaMode;        // 0 = Mandelbrot (dc != 0, dz0 = 0), 1 = Julia (dc = 0, dz0 != 0)
uniform int uRebaseIdx;        // 0 for Mandelbrot / origin-ref Julia; critical-orbit offset for off-origin Julia
uniform int uRebaseLen;        // End index of rebase orbit (equals uRefLen when uRebaseIdx == 0)
uniform int uUseBLA;
uniform int uBlaMaxLevel;
uniform int uBlaOffsets[24];
uniform int uBlaCounts[24];

uniform ivec2 uScreenSize;
uniform ivec2 uTileSize;
uniform int uTileMode;     // 0 = Bayer 8x8 atlas, 1 = Contiguous tile-batch
uniform ivec2 uTileOrigin;
// Offset from reference point to viewport center in FloatExp (separate re, im)
uniform float uOffReM;
uniform int uOffReE;
uniform float uOffImM;
uniform int uOffImE;
// Pixel spacing in FloatExp
uniform float uPixelStepM;
uniform int uPixelStepE;
uniform vec2 uJitter;

uniform int uMaxIter;
uniform int uBatchIters;

layout(location = 0) out vec4 outStateA;
layout(location = 1) out ivec4 outStateB;
layout(location = 2) out vec4 outResult;

const int ZERO_EXP = -1000000;

struct FE2 {
  vec2 v;
  int e;
};

FE2 feNormalize(vec2 v, int e) {
  float m = max(abs(v.x), abs(v.y));
  if (m == 0.0 || e <= -500000) {
    return FE2(vec2(0.0), ZERO_EXP);
  }
  int bits = floatBitsToInt(m);
  int de = ((bits >> 23) & 0xFF) - 127;
  if (de == -127) {
    // Subnormal float: boost by 2^24
    v *= 16777216.0;
    e -= 24;
    m = max(abs(v.x), abs(v.y));
    de = ((floatBitsToInt(m) >> 23) & 0xFF) - 127;
  }
  if (de != 0) {
    int shiftExp = clamp(127 - de, 1, 254);
    float s = intBitsToFloat(shiftExp << 23);
    v *= s;
    e += de;
  }
  return FE2(v, e);
}

FE2 feFromScalars(float xm, int xe, float ym, int ye) {
  bool xz = (xm == 0.0 || xe <= -500000);
  bool yz = (ym == 0.0 || ye <= -500000);
  if (xz && yz) return FE2(vec2(0.0), ZERO_EXP);
  if (xz) return feNormalize(vec2(0.0, ym), ye);
  if (yz) return feNormalize(vec2(xm, 0.0), xe);
  int maxE = max(xe, ye);
  int dx = xe - maxE;
  int dy = ye - maxE;
  float x = (dx < -26) ? 0.0 : xm * intBitsToFloat((127 + dx) << 23);
  float y = (dy < -26) ? 0.0 : ym * intBitsToFloat((127 + dy) << 23);
  return feNormalize(vec2(x, y), maxE);
}

FE2 feAdd(FE2 a, FE2 b) {
  if (a.e <= -500000) return b;
  if (b.e <= -500000) return a;
  if (b.e > a.e) {
    FE2 tmp = a;
    a = b;
    b = tmp;
  }
  int diff = b.e - a.e; // <= 0
  if (diff < -26) return a;
  float s = intBitsToFloat((127 + diff) << 23);
  return feNormalize(a.v + b.v * s, a.e);
}

FE2 feMul(FE2 a, FE2 b) {
  if (a.e <= -500000 || b.e <= -500000) return FE2(vec2(0.0), ZERO_EXP);
  vec2 p = vec2(a.v.x * b.v.x - a.v.y * b.v.y, a.v.x * b.v.y + a.v.y * b.v.x);
  return feNormalize(p, a.e + b.e);
}

FE2 feMulVec2(vec2 z, FE2 a) {
  if (a.e <= -500000 || (z.x == 0.0 && z.y == 0.0)) return FE2(vec2(0.0), ZERO_EXP);
  vec2 p = vec2(z.x * a.v.x - z.y * a.v.y, z.x * a.v.y + z.y * a.v.x);
  return feNormalize(p, a.e);
}

FE2 feSquare(FE2 a) {
  if (a.e <= -500000) return FE2(vec2(0.0), ZERO_EXP);
  // 2-multiply complex squaring
  vec2 p = vec2((a.v.x + a.v.y) * (a.v.x - a.v.y), 2.0 * a.v.x * a.v.y);
  return feNormalize(p, a.e * 2);
}

bool feMagLess(FE2 a, FE2 b) {
  if (b.e <= -500000) return false;
  if (a.e <= -500000) return true;
  int diff = a.e - b.e;
  if (diff <= -2) return true;
  if (diff >= 2) return false;
  float s = intBitsToFloat((127 + diff) << 23);
  return dot(a.v, a.v) * s * s < dot(b.v, b.v);
}

bool feMagLessScalar(FE2 d, float rM, int rE) {
  if (rM <= 0.0) return false;
  if (d.e <= -500000) return true;
  int diff = d.e - rE;
  if (diff <= -2) return true;
  if (diff >= 1) return false;
  float s = intBitsToFloat((127 + diff) << 23);
  return dot(d.v, d.v) * s * s < rM * rM;
}

bool feIsEscaped(FE2 z, out float log2Mag) {
  log2Mag = 0.0;
  if (z.e < 7) return false;
  if (z.e >= 9) {
    log2Mag = float(z.e) + 0.5 * log2(max(dot(z.v, z.v), 1.0));
    return true;
  }
  // z.e is 7 or 8: check |z|^2 > 65536 (R = 256, log2(R) = 8)
  float s = intBitsToFloat((127 + z.e) << 23);
  vec2 zv = z.v * s;
  float r2 = dot(zv, zv);
  if (r2 > 65536.0) {
    log2Mag = 0.5 * log2(r2);
    return true;
  }
  return false;
}

FE2 fetchOrbitFE(int idx) {
  int x = idx & 4095;
  int y = idx >> 12;
  vec4 t = texelFetch(uOrbitTex, ivec2(x, y), 0);
  return FE2(t.xy, int(t.z));
}

void fetchBLA(int nodeIdx, out vec4 t0, out vec4 t1) {
  int tx = (nodeIdx & 2047) << 1;
  int ty = nodeIdx >> 11;
  t0 = texelFetch(uBlaTex, ivec2(tx, ty), 0);
  t1 = texelFetch(uBlaTex, ivec2(tx + 1, ty), 0);
}

// Fast trailing zero count for positive int m < 2^24
int ctzPos(int m) {
  int lb = m & -m;
  return ((floatBitsToInt(float(lb)) >> 23) & 0xFF) - 127;
}

void main() {
  ivec2 aCoord = ivec2(gl_FragCoord.xy);
  vec4 stA = texelFetch(uStateA, aCoord, 0);
  ivec4 stB = texelFetch(uStateB, aCoord, 0);
  vec4 res = texelFetch(uResult, aCoord, 0);

  int status = stB.w;
  if (status == 2 || status == 3) {
    outStateA = stA;
    outStateB = stB;
    outResult = res;
    return;
  }
  if (status == 4 && stB.z >= uMaxIter) {
    outStateA = stA;
    outStateB = stB;
    outResult = res;
    return;
  }

  int px, py;
  if (uTileMode != 0) {
    px = uTileOrigin.x + aCoord.x;
    py = uTileOrigin.y + aCoord.y;
  } else {
    // Inverse Bayer atlas mapping
    int ox = aCoord.x / uTileSize.x;
    int oy = aCoord.y / uTileSize.y;
    int tx = aCoord.x - ox * uTileSize.x;
    int ty = aCoord.y - oy * uTileSize.y;
    px = (tx << 3) | ox;
    py = (ty << 3) | oy;
  }

  if (px >= uScreenSize.x || py >= uScreenSize.y) {
    outStateA = stA;
    outStateB = ivec4(ZERO_EXP, 0, 0, 3);
    outResult = vec4(-1.0, 1.0, 0.0, 0.0);
    return;
  }

  // Compute pixel offset: dc for Mandelbrot, or dz0 for Julia (where dc == 0)
  vec2 pixOff = vec2(
    float(px) + 0.5 + uJitter.x - 0.5 * float(uScreenSize.x),
    float(py) + 0.5 + uJitter.y - 0.5 * float(uScreenSize.y)
  );
  FE2 pixFE = feNormalize(pixOff * uPixelStepM, uPixelStepE);
  FE2 refOffFE = feFromScalars(uOffReM, uOffReE, uOffImM, uOffImE);
  FE2 pixDelta = feAdd(refOffFE, pixFE);
  FE2 dc;
  if (uJuliaMode != 0) {
    dc = FE2(vec2(0.0), ZERO_EXP);
  } else {
    dc = pixDelta;
  }

  FE2 delta;
  int m;
  int iter;

  if (status == 0) {
    if (uJuliaMode != 0) {
      delta = pixDelta;
    } else {
      delta = FE2(vec2(0.0), ZERO_EXP);
    }
    m = 0;
    iter = 0;
    status = 1;
  } else {
    delta = FE2(stA.xy, stB.x);
    m = stB.y;
    iter = stB.z;
    status = 1;
  }

  // Note: each step in uBatchIters can skip MANY iterations when BLA hits!
  int stepBudget = uBatchIters;
  float smoothVal = -1.0;

  for (int s = 0; s < stepBudget; s++) {
    if (iter >= uMaxIter) {
      status = 4;
      smoothVal = -1.0;
      break;
    }

    bool skipped = false;
    if (uUseBLA != 0 && m > 0 && m < uRefLen && uBlaMaxLevel > 0) {
      int maxK = min(uBlaMaxLevel, ctzPos(m));
      for (int k = maxK; k >= 1; k--) {
        int skipLen = 1 << k;
        if (iter + skipLen > uMaxIter) continue;
        int idx = m >> k;
        if (idx >= uBlaCounts[k]) continue;

        vec4 t0, t1;
        fetchBLA(uBlaOffsets[k] + idx, t0, t1);
        float rM = t1.z;
        int rE = int(t1.w);
        if (feMagLessScalar(delta, rM, rE)) {
          FE2 A = FE2(t0.xy, int(t1.x));
          if (uJuliaMode != 0) {
            delta = feMul(A, delta);
          } else {
            FE2 B = FE2(t0.zw, int(t1.y));
            delta = feAdd(feMul(A, delta), feMul(B, dc));
          }
          m += skipLen;
          iter += skipLen;
          skipped = true;
          break;
        }
      }
    }

    if (!skipped) {
      FE2 Zm = fetchOrbitFE(m);
      // delta_{n+1} = 2 * Z_m * delta_n + delta_n^2 + dc (exact FloatExp2 even for |Z_m| < 2^-126!)
      FE2 twoZm = FE2(Zm.v, (Zm.e <= -500000) ? Zm.e : (Zm.e + 1));
      FE2 term1 = feMul(twoZm, delta);
      FE2 term2 = feSquare(delta);
      if (uJuliaMode != 0) {
        delta = feAdd(term1, term2);
      } else {
        delta = feAdd(feAdd(term1, term2), dc);
      }
      m += 1;
      iter += 1;
    }

    // Reconstruct full z = Z_m + delta in exact FloatExp2
    FE2 Znext = fetchOrbitFE(m);
    FE2 z = feAdd(Znext, delta);

    float log2Mag;
    if (feIsEscaped(z, log2Mag)) {
      smoothVal = float(iter) + 1.0 - log2(max(log2Mag, 1.0));
      status = 2;
      break;
    }

    // Zhuoran Rebasing: exact reset to critical orbit (Z[uRebaseIdx] == 0) whenever |z| < |delta| or orbit ends
    int curEnd = (m <= uRefLen) ? uRefLen : uRebaseLen;
    if (m >= curEnd || feMagLess(z, delta)) {
      delta = z;
      m = uRebaseIdx;
    }
  }

  if (status == 1 && iter >= uMaxIter) {
    status = 4;
    smoothVal = -1.0;
  }

  outStateA = vec4(delta.v.x, delta.v.y, 0.0, 0.0);
  outStateB = ivec4(delta.e, m, iter, status);
  outResult = (status >= 2) ? vec4(smoothVal, 1.0, 0.0, 0.0) : res;
}
`;

// ============================================================================
// Viewport Cache Reprojection Shader (Exact Pixel Reuse on Pan!)
// Copies DONE pixels from previous frame's Bayer atlas into shifted coordinates.
// ============================================================================
export const REPROJECT_CACHE_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uPrevStateA;
uniform highp isampler2D uPrevStateB;
uniform sampler2D uPrevResult;

uniform ivec2 uScreenSize;
uniform ivec2 uTileSize;
uniform ivec2 uPrevScreenSize;
uniform ivec2 uPrevTileSize;
uniform ivec2 uPixelShift; // oldPx = newPx + shift.x, oldPy = newPy + shift.y
uniform int uKeepState;    // 1 if exact same reference orbit & mode (can even keep ACTIVE/MAXED), 0 if only DONE results

layout(location = 0) out vec4 outStateA;
layout(location = 1) out ivec4 outStateB;
layout(location = 2) out vec4 outResult;

void main() {
  ivec2 aCoord = ivec2(gl_FragCoord.xy);
  int ox = aCoord.x / uTileSize.x;
  int oy = aCoord.y / uTileSize.y;
  int tx = aCoord.x - ox * uTileSize.x;
  int ty = aCoord.y - oy * uTileSize.y;
  int px = (tx << 3) | ox;
  int py = (ty << 3) | oy;

  int oldPx = px + uPixelShift.x;
  int oldPy = py + uPixelShift.y;

  if (px < uScreenSize.x && py < uScreenSize.y &&
      oldPx >= 0 && oldPx < uPrevScreenSize.x &&
      oldPy >= 0 && oldPy < uPrevScreenSize.y) {
    int oox = oldPx & 7;
    int ooy = oldPy & 7;
    int otx = oldPx >> 3;
    int oty = oldPy >> 3;
    ivec2 oldACoord = ivec2(oox * uPrevTileSize.x + otx, ooy * uPrevTileSize.y + oty);

    ivec4 prevB = texelFetch(uPrevStateB, oldACoord, 0);
    int st = prevB.w;
    bool validReuse = (st == 2 || st == 3) || (uKeepState != 0 && (st == 1 || st == 4));
    if (validReuse) {
      outStateA = texelFetch(uPrevStateA, oldACoord, 0);
      outStateB = prevB;
      outResult = texelFetch(uPrevResult, oldACoord, 0);
      return;
    }
  }

  outStateA = vec4(0.0);
  outStateB = ivec4(-1000000, 0, 0, 0); // UNINITIALIZED
  outResult = vec4(0.0);
}
`;

// ============================================================================
// Display Shader: Hierarchical Bayer Fallback + Cached Backdrop + Gradient + 3D Relief
// ============================================================================
export const DISPLAY_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uResultTex;       // Current Bayer atlas results
uniform highp isampler2D uStateBTex;// Current Bayer atlas status
uniform sampler2D uGradientTex;     // 512x1 RGBA8 custom gradient lookup
uniform sampler2D uCacheTex;        // Previous rendered RGB snapshot for smooth pan/zoom backdrop
uniform highp sampler2DArray uAaSamplesTex; // Raw R32F smoothIter per completed SSAA subpixel sample

uniform ivec2 uScreenSize;
uniform ivec2 uTileSize;
uniform vec2 uCanvasSize;

uniform int uHasCache;
uniform vec2 uCacheOffset;  // UV offset: cacheUV = screenUV * uCacheScale + uCacheOffset
uniform float uCacheScale;

uniform int uAaSampleCount; // Number of completed SSAA layers stored in uAaSamplesTex (0..16)
uniform float uGradScale;
uniform float uGradOffset;
uniform int uColorCurve;    // 0 = Log, 1 = Sqrt, 2 = Linear
uniform int uWrapMode;      // 0 = Cyclic, 1 = Mirror
uniform float uRelief;      // 0..1 3D Blinn-Phong slope lighting strength
uniform float uReliefRadius;// Resolution-independent relief radius & height scale (0.25..8.0)
uniform float uZoomLog10;   // log10(zoom) for scale-aware relief compensation at deep zooms
uniform float uLightAngle;  // Light azimuth in radians
uniform vec3 uInteriorColor;

out vec4 fragColor;

vec4 fetchAtlasResult(int px, int py, out int status) {
  int cx = clamp(px, 0, uScreenSize.x - 1);
  int cy = clamp(py, 0, uScreenSize.y - 1);
  int ox = cx & 7;
  int oy = cy & 7;
  int tx = cx >> 3;
  int ty = cy >> 3;
  ivec2 ac = ivec2(ox * uTileSize.x + tx, oy * uTileSize.y + ty);
  status = texelFetch(uStateBTex, ac, 0).w;
  return texelFetch(uResultTex, ac, 0);
}

// Resolve pixel from finest DONE tier (1x1 -> 2x2 -> 4x4 -> 8x8)
bool resolvePixel(int px, int py, out float smoothIter, out int resolvedStride, out ivec2 resolvedCoord) {
  int st;
  vec4 r = fetchAtlasResult(px, py, st);
  if (st >= 2) {
    smoothIter = r.x;
    resolvedStride = 1;
    resolvedCoord = ivec2(px, py);
    return true;
  }
  ivec2 p2 = ivec2(px & ~1, py & ~1);
  r = fetchAtlasResult(p2.x, p2.y, st);
  if (st >= 2) {
    smoothIter = r.x;
    resolvedStride = 2;
    resolvedCoord = p2;
    return true;
  }
  ivec2 p4 = ivec2(px & ~3, py & ~3);
  r = fetchAtlasResult(p4.x, p4.y, st);
  if (st >= 2) {
    smoothIter = r.x;
    resolvedStride = 4;
    resolvedCoord = p4;
    return true;
  }
  ivec2 p8 = ivec2(px & ~7, py & ~7);
  r = fetchAtlasResult(p8.x, p8.y, st);
  if (st >= 2) {
    smoothIter = r.x;
    resolvedStride = 8;
    resolvedCoord = p8;
    return true;
  }
  smoothIter = -1.0;
  resolvedStride = 8;
  resolvedCoord = p8;
  return false;
}

float mapIter(float nu) {
  if (uColorCurve == 0) {
    // Logarithmic curve: lush detail across huge iteration ranges
    return log(1.0 + max(nu, 0.0)) * 0.35 * uGradScale + uGradOffset;
  } else if (uColorCurve == 1) {
    // Square root curve: balanced mid-range filaments
    return sqrt(max(nu, 0.0)) * 0.12 * uGradScale + uGradOffset;
  } else {
    // Linear curve: classic rapid cycling
    return max(nu, 0.0) * 0.025 * uGradScale + uGradOffset;
  }
}

vec3 sampleGradient(float t) {
  float u;
  if (uWrapMode == 0) {
    u = fract(t);
  } else {
    float f = fract(t * 0.5) * 2.0;
    u = f <= 1.0 ? f : (2.0 - f);
  }
  return texture(uGradientTex, vec2(u, 0.5)).rgb;
}

// Resolution-independent + zoom-compensated 3D Blinn-Phong relief lighting.
// (gx, gy) are normalized screen-space derivatives (d(h)/d(vp_coord) * 2/900).
vec3 applyReliefGrad(vec3 col, float gx, float gy) {
  // Compensate for log(1 + nu) slope compression at high zoom depths
  float zoomComp = 1.0 + 0.35 * max(0.0, uZoomLog10);
  float gain = 4.2 * uReliefRadius * zoomComp;
  vec3 normal = normalize(vec3(-gx * gain, -gy * gain, 1.0));

  vec3 lightDir = normalize(vec3(cos(uLightAngle) * 0.72, sin(uLightAngle) * 0.72, 0.7));
  vec3 viewDir = vec3(0.0, 0.0, 1.0);
  vec3 halfDir = normalize(lightDir + viewDir);

  float diff = clamp(dot(normal, lightDir), 0.0, 1.0);
  float spec = pow(clamp(dot(normal, halfDir), 0.0, 1.0), 28.0);
  float ambient = 0.28;

  vec3 lit = col * (ambient + 0.88 * diff) + vec3(0.45) * spec;
  return mix(col, lit, uRelief);
}

// Compute one-sided-safe central difference when one neighbor hits interior (< 0)
float safeDiff(float hC, float hPos, bool validPos, float hNeg, bool validNeg) {
  if (validPos && validNeg) return hPos - hNeg;
  if (validPos) return 2.0 * (hPos - hC);
  if (validNeg) return 2.0 * (hC - hNeg);
  return 0.0;
}

float atlasHeight(int x, int y, out bool valid) {
  int st;
  vec4 r = fetchAtlasResult(x, y, st);
  valid = (st >= 2 && r.x >= 0.0);
  return valid ? log(1.0 + r.x) : 0.0;
}

float aaLayerHeight(int x, int y, int layer, out bool valid) {
  int cx = clamp(x, 0, uScreenSize.x - 1);
  int cy = clamp(y, 0, uScreenSize.y - 1);
  float s = texelFetch(uAaSamplesTex, ivec3(cx, cy, layer), 0).r;
  valid = (s >= 0.0);
  return valid ? log(1.0 + s) : 0.0;
}

vec3 shadeSmooth(float smoothIter, int stride, ivec2 baseCoord) {
  if (smoothIter < 0.0) {
    return uInteriorColor;
  }
  vec3 col = sampleGradient(mapIter(smoothIter));

  if (uRelief > 0.001) {
    // Physical viewport-normalized sampling step (independent of resolution scale!)
    float vpScale = float(uScreenSize.y) / 900.0;
    int desiredStep = max(1, int(round(uReliefRadius * vpScale)));
    int step = max(stride, ((desiredStep + stride - 1) / stride) * stride);
    float normCard = vpScale / float(step);

    float hC = log(1.0 + smoothIter);
    bool vR, vL, vU, vD;
    float hR = atlasHeight(baseCoord.x + step, baseCoord.y, vR);
    float hL = atlasHeight(baseCoord.x - step, baseCoord.y, vL);
    float hU = atlasHeight(baseCoord.x, baseCoord.y + step, vU);
    float hD = atlasHeight(baseCoord.x, baseCoord.y - step, vD);

    float gx = safeDiff(hC, hR, vR, hL, vL) * normCard;
    float gy = safeDiff(hC, hU, vU, hD, vD) * normCard;

    // 8-tap isotropic circular stencil when step > stride for silky ghost-free wide bevels
    if (step >= stride * 2) {
      int diag = max(stride, ((int(round(float(step) * 0.7071)) + stride - 1) / stride) * stride);
      float normDiag = vpScale / float(diag);
      bool vUR, vUL, vDR, vDL;
      float hUR = atlasHeight(baseCoord.x + diag, baseCoord.y + diag, vUR);
      float hUL = atlasHeight(baseCoord.x - diag, baseCoord.y + diag, vUL);
      float hDR = atlasHeight(baseCoord.x + diag, baseCoord.y - diag, vDR);
      float hDL = atlasHeight(baseCoord.x - diag, baseCoord.y - diag, vDL);

      float dGx = 0.5 * (safeDiff(hC, hUR, vUR, hUL, vUL) + safeDiff(hC, hDR, vDR, hDL, vDL)) * normDiag;
      float dGy = 0.5 * (safeDiff(hC, hUR, vUR, hDR, vDR) + safeDiff(hC, hUL, vUL, hDL, vDL)) * normDiag;
      gx = 0.5 * (gx + dGx);
      gy = 0.5 * (gy + dGy);
    }

    col = applyReliefGrad(col, gx, gy);
  }
  return col;
}

vec3 shadeSampleLayer(float smoothIter, int px, int py, int layer) {
  if (smoothIter < 0.0) {
    return uInteriorColor;
  }
  vec3 col = sampleGradient(mapIter(smoothIter));

  if (uRelief > 0.001) {
    float vpScale = float(uScreenSize.y) / 900.0;
    int step = max(1, int(round(uReliefRadius * vpScale)));
    float normCard = vpScale / float(step);

    float hC = log(1.0 + smoothIter);
    bool vR, vL, vU, vD;
    float hR = aaLayerHeight(px + step, py, layer, vR);
    float hL = aaLayerHeight(px - step, py, layer, vL);
    float hU = aaLayerHeight(px, py + step, layer, vU);
    float hD = aaLayerHeight(px, py - step, layer, vD);

    float gx = safeDiff(hC, hR, vR, hL, vL) * normCard;
    float gy = safeDiff(hC, hU, vU, hD, vD) * normCard;

    if (step >= 2) {
      int diag = max(1, int(round(float(step) * 0.7071)));
      float normDiag = vpScale / float(diag);
      bool vUR, vUL, vDR, vDL;
      float hUR = aaLayerHeight(px + diag, py + diag, layer, vUR);
      float hUL = aaLayerHeight(px - diag, py + diag, layer, vUL);
      float hDR = aaLayerHeight(px + diag, py - diag, layer, vDR);
      float hDL = aaLayerHeight(px - diag, py - diag, layer, vDL);

      float dGx = 0.5 * (safeDiff(hC, hUR, vUR, hUL, vUL) + safeDiff(hC, hDR, vDR, hDL, vDL)) * normDiag;
      float dGy = 0.5 * (safeDiff(hC, hUR, vUR, hDR, vDR) + safeDiff(hC, hUL, vUL, hDL, vDL)) * normDiag;
      gx = 0.5 * (gx + dGx);
      gy = 0.5 * (gy + dGy);
    }

    col = applyReliefGrad(col, gx, gy);
  }
  return col;
}

void main() {
  vec2 screenUV = gl_FragCoord.xy / uCanvasSize;
  int px = clamp(int(floor(screenUV.x * float(uScreenSize.x))), 0, uScreenSize.x - 1);
  int py = clamp(int(floor(screenUV.y * float(uScreenSize.y))), 0, uScreenSize.y - 1);

  // Live real-time SSAA / Batch shading from raw R32F subpixel sample layers!
  // Preserves full anti-aliasing instantaneously across all shader, gradient, and lighting edits.
  if (uAaSampleCount > 0) {
    vec3 sumCol = vec3(0.0);
    int validSamples = 0;
    for (int s = 0; s < 16; s++) {
      if (s >= uAaSampleCount) break;
      float si = texelFetch(uAaSamplesTex, ivec3(px, py, s), 0).r;
      // Sentinel < -1.5 means this contiguous batch tile hasn't finished sample s yet
      if (si < -1.5) continue;
      sumCol += shadeSampleLayer(si, px, py, s);
      validSamples++;
    }
    if (validSamples > 0) {
      fragColor = vec4(sumCol / float(validSamples), 1.0);
      return;
    }
    // Unfinished tile in Batch Mode sample 0: seamlessly show reprojected viewport cache!
    if (uHasCache != 0) {
      vec2 cacheUV = screenUV * uCacheScale + uCacheOffset;
      if (cacheUV.x >= 0.0 && cacheUV.x <= 1.0 && cacheUV.y >= 0.0 && cacheUV.y <= 1.0) {
        fragColor = vec4(texture(uCacheTex, cacheUV).rgb, 1.0);
        return;
      }
    }
    fragColor = vec4(uInteriorColor * 0.85 + vec3(0.02, 0.025, 0.04), 1.0);
    return;
  }

  float smoothIter;
  int stride;
  ivec2 baseCoord;
  bool resolved = resolvePixel(px, py, smoothIter, stride, baseCoord);

  if (resolved) {
    vec3 col = shadeSmooth(smoothIter, stride, baseCoord);
    fragColor = vec4(col, 1.0);
    return;
  }

  // Pixel still computing in coarsest pass: seamlessly show reprojected viewport cache!
  if (uHasCache != 0) {
    vec2 cacheUV = screenUV * uCacheScale + uCacheOffset;
    if (cacheUV.x >= 0.0 && cacheUV.x <= 1.0 && cacheUV.y >= 0.0 && cacheUV.y <= 1.0) {
      fragColor = vec4(texture(uCacheTex, cacheUV).rgb, 1.0);
      return;
    }
  }

  vec3 fallback = uInteriorColor * 0.85 + vec3(0.02, 0.025, 0.04);
  fragColor = vec4(fallback, 1.0);
}
`;

// ============================================================================
// Pure Cache Blit Shader (Used during active smooth pan/zoom gestures at 60fps
// and to snapshot the displayed image into the Viewport Cache texture)
// ============================================================================
export const CACHE_BLIT_FS = `#version 300 es
precision highp float;

uniform sampler2D uTex;
uniform vec2 uCanvasSize;
uniform vec2 uOffset;
uniform float uScale;
uniform vec3 uBgColor;

out vec4 fragColor;

void main() {
  vec2 uv = (gl_FragCoord.xy / uCanvasSize) * uScale + uOffset;
  if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
    fragColor = vec4(texture(uTex, uv).rgb, 1.0);
  } else {
    fragColor = vec4(uBgColor, 1.0);
  }
}
`;

// ============================================================================
// Active Pixel Check Shader (paired with ANY_SAMPLES_PASSED_CONSERVATIVE query)
// Discards all non-active pixels so GPU reports asynchronously when a tier finishes.
// ============================================================================
export const ACTIVE_CHECK_FS = `#version 300 es
precision highp float;
precision highp int;

uniform highp isampler2D uStateBTex;
out vec4 fragColor;

void main() {
  int st = texelFetch(uStateBTex, ivec2(gl_FragCoord.xy), 0).w;
  if (st != 0 && st != 1) {
    discard;
  }
  fragColor = vec4(1.0);
}
`;

// ============================================================================
// Fast Hardware Float32 Perturbation Compute Shader (Zooms ~2,000x to ~10^25)
// Pure hardware vec2 FMA + Zhuoran Rebasing + BLA (4-byte R32F radius pre-check)
// Automatically selected whenever orbit, BLA, and pixelStep exponents stay inside
// safe float32 range; falls back to full FloatExp2 automatically at deeper zooms.
// ============================================================================
export const PERTURB_FAST_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uStateA;
uniform highp isampler2D uStateB;
uniform sampler2D uResult;

uniform sampler2D uOrbitFastTex;  // RG32F, width 4096: Z_m = (re, im)
uniform sampler2D uBlaABTex;      // RGBA32F, width 4096: (Ax, Ay, Bx, By)
uniform sampler2D uBlaRadTex;     // R32F, width 4096: validity radius r
uniform int uRefLen;
uniform int uJuliaMode;           // 0 = Mandelbrot, 1 = Julia
uniform int uRebaseIdx;
uniform int uRebaseLen;
uniform int uUseBLA;
uniform int uBlaMaxLevel;
uniform int uBlaOffsets[24];
uniform int uBlaCounts[24];

uniform ivec2 uScreenSize;
uniform ivec2 uTileSize;
uniform int uTileMode;     // 0 = Bayer 8x8 atlas, 1 = Contiguous tile-batch
uniform ivec2 uTileOrigin;
uniform vec2 uRefOffset;   // (center - ref) in float32
uniform float uPixelStep;  // complex units per pixel in float32
uniform vec2 uJitter;

uniform int uMaxIter;
uniform int uBatchIters;

layout(location = 0) out vec4 outStateA;
layout(location = 1) out ivec4 outStateB;
layout(location = 2) out vec4 outResult;

vec2 fetchOrbitFast(int idx) {
  return texelFetch(uOrbitFastTex, ivec2(idx & 4095, idx >> 12), 0).rg;
}

float fetchBLARadius(int nodeIdx) {
  return texelFetch(uBlaRadTex, ivec2(nodeIdx & 4095, nodeIdx >> 12), 0).r;
}

vec4 fetchBLAAB(int nodeIdx) {
  return texelFetch(uBlaABTex, ivec2(nodeIdx & 4095, nodeIdx >> 12), 0);
}

int ctzPos(int m) {
  int lb = m & -m;
  return ((floatBitsToInt(float(lb)) >> 23) & 0xFF) - 127;
}

void main() {
  ivec2 aCoord = ivec2(gl_FragCoord.xy);
  vec4 stA = texelFetch(uStateA, aCoord, 0);
  ivec4 stB = texelFetch(uStateB, aCoord, 0);
  vec4 res = texelFetch(uResult, aCoord, 0);

  int status = stB.w;
  if (status == 2 || status == 3) {
    outStateA = stA;
    outStateB = stB;
    outResult = res;
    return;
  }
  if (status == 4 && stB.z >= uMaxIter) {
    outStateA = stA;
    outStateB = stB;
    outResult = res;
    return;
  }

  int px, py;
  if (uTileMode != 0) {
    px = uTileOrigin.x + aCoord.x;
    py = uTileOrigin.y + aCoord.y;
  } else {
    int ox = aCoord.x / uTileSize.x;
    int oy = aCoord.y / uTileSize.y;
    int tx = aCoord.x - ox * uTileSize.x;
    int ty = aCoord.y - oy * uTileSize.y;
    px = (tx << 3) | ox;
    py = (ty << 3) | oy;
  }

  if (px >= uScreenSize.x || py >= uScreenSize.y) {
    outStateA = stA;
    outStateB = ivec4(0, 0, 0, 3);
    outResult = vec4(-1.0, 1.0, 0.0, 0.0);
    return;
  }

  vec2 pixOff = vec2(
    float(px) + 0.5 + uJitter.x - 0.5 * float(uScreenSize.x),
    float(py) + 0.5 + uJitter.y - 0.5 * float(uScreenSize.y)
  );
  vec2 pixDelta = uRefOffset + pixOff * uPixelStep;
  vec2 dc = (uJuliaMode != 0) ? vec2(0.0) : pixDelta;

  vec2 delta;
  int m;
  int iter;

  if (status == 0) {
    delta = (uJuliaMode != 0) ? pixDelta : vec2(0.0);
    m = 0;
    iter = 0;
    status = 1;
  } else {
    delta = stA.xy;
    m = stB.y;
    iter = stB.z;
    status = 1;
  }

  int stepBudget = uBatchIters;
  float smoothVal = -1.0;

  for (int s = 0; s < stepBudget; s++) {
    if (iter >= uMaxIter) {
      status = 4;
      smoothVal = -1.0;
      break;
    }

    bool skipped = false;
    if (uUseBLA != 0 && m > 0 && m < uRefLen && uBlaMaxLevel > 0) {
      int maxK = min(uBlaMaxLevel, ctzPos(m));
      float md = max(abs(delta.x), abs(delta.y));
      for (int k = maxK; k >= 1; k--) {
        int skipLen = 1 << k;
        if (iter + skipLen > uMaxIter) continue;
        int idx = m >> k;
        if (idx >= uBlaCounts[k]) continue;

        int nodeIdx = uBlaOffsets[k] + idx;
        float r = fetchBLARadius(nodeIdx);
        if (r <= 0.0 || md >= r) continue;
        bool valid = (md < r * 0.70710678);
        if (!valid) {
          float sc = (r < 1e-15) ? 1.8446744e19 : 1.0;
          vec2 ds = delta * sc;
          float rs = r * sc;
          valid = (dot(ds, ds) < rs * rs);
        }
        if (valid) {
          vec4 ab = fetchBLAAB(nodeIdx);
          vec2 ad = vec2(ab.x * delta.x - ab.y * delta.y, ab.x * delta.y + ab.y * delta.x);
          if (uJuliaMode != 0) {
            delta = ad;
          } else {
            vec2 bc = vec2(ab.z * dc.x - ab.w * dc.y, ab.z * dc.y + ab.w * dc.x);
            delta = ad + bc;
          }
          m += skipLen;
          iter += skipLen;
          skipped = true;
          break;
        }
      }
    }

    if (!skipped) {
      vec2 Zm = fetchOrbitFast(m);
      vec2 twoZm = 2.0 * Zm;
      vec2 lin = vec2(twoZm.x * delta.x - twoZm.y * delta.y, twoZm.x * delta.y + twoZm.y * delta.x);
      vec2 sq = vec2((delta.x + delta.y) * (delta.x - delta.y), 2.0 * delta.x * delta.y);
      delta = lin + sq + dc;
      m += 1;
      iter += 1;
    }

    vec2 Znext = fetchOrbitFast(m);
    vec2 z = Znext + delta;

    float mz = max(abs(z.x), abs(z.y));
    if (mz > 181.0) {
      float r2 = dot(z, z);
      if (r2 > 65536.0) {
        smoothVal = float(iter) + 1.0 - log2(0.5 * log2(max(r2, 4.0)));
        status = 2;
        break;
      }
    }

    // Underflow-safe Zhuoran rebasing down to 10^-30
    int curEnd = (m <= uRefLen) ? uRefLen : uRebaseLen;
    bool doRebase = (m >= curEnd);
    if (!doRebase) {
      float md = max(abs(delta.x), abs(delta.y));
      if (mz < md * 1.414214) {
        float cm = max(md, mz);
        float sc = (cm < 1e-15) ? 1.8446744e19 : 1.0;
        vec2 zs = z * sc;
        vec2 ds = delta * sc;
        doRebase = (dot(zs, zs) < dot(ds, ds));
      }
    }
    if (doRebase) {
      delta = z;
      m = uRebaseIdx;
    }
  }

  if (status == 1 && iter >= uMaxIter) {
    status = 4;
    smoothVal = -1.0;
  }

  outStateA = vec4(delta.x, delta.y, 0.0, 0.0);
  outStateB = ivec4(0, m, iter, status);
  outResult = (status >= 2) ? vec4(smoothVal, 1.0, 0.0, 0.0) : res;
}
`;

// ============================================================================
// Copy Completed Contiguous Batch Tile -> Dense R32F Layer in SSAA Texture Array
// ============================================================================
export const COPY_BATCH_TILE_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTileResultTex;
uniform highp isampler2D uTileStateBTex;
uniform ivec2 uTileOrigin;

out float outSmoothIter;

void main() {
  ivec2 local = ivec2(gl_FragCoord.xy) - uTileOrigin;
  int st = texelFetch(uTileStateBTex, local, 0).w;
  outSmoothIter = (st >= 2) ? texelFetch(uTileResultTex, local, 0).x : -1.0;
}
`;

// ============================================================================
// Unpack Completed Bayer Atlas Sample -> Dense R32F Layer in SSAA Texture Array
// Preserves raw smoothIter per subpixel sample so shader edits stay anti-aliased at 60fps.
// ============================================================================
export const UNPACK_AA_LAYER_FS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uResultTex;
uniform highp isampler2D uStateBTex;
uniform ivec2 uScreenSize;
uniform ivec2 uTileSize;

out float outSmoothIter;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int cx = clamp(p.x, 0, uScreenSize.x - 1);
  int cy = clamp(p.y, 0, uScreenSize.y - 1);
  int ox = cx & 7;
  int oy = cy & 7;
  int tx = cx >> 3;
  int ty = cy >> 3;
  ivec2 ac = ivec2(ox * uTileSize.x + tx, oy * uTileSize.y + ty);
  int st = texelFetch(uStateBTex, ac, 0).w;
  outSmoothIter = (st >= 2) ? texelFetch(uResultTex, ac, 0).x : -1.0;
}
`;

