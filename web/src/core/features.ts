/**
 * Feature extraction for 21 MediaPipe hand landmarks.
 * MUST stay mathematically identical to `server/app/ml/features.py`.
 */

export type Vec3 = [number, number, number];
export type HandLandmarks = Vec3[]; // length 21

const EPS = 1e-8;

const V1_IDX = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19];
const V2_IDX = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];

const COMPARE_V1 = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17];
const COMPARE_V2 = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19];

const FINGERTIP_INDICES = [4, 8, 12, 16, 20];

export const LEGACY_DIM = 15;
export const ENHANCED_DIM = 94;

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function norm(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

function safeNormalize(v: Vec3): Vec3 {
  const n = norm(v);
  if (n < EPS) return [0, 0, 0];
  return [v[0] / n, v[1] / n, v[2] / n];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function extractLegacy15Features(landmarks: HandLandmarks): Float32Array {
  if (landmarks.length !== 21) {
    throw new Error(`Expected 21 landmarks, got ${landmarks.length}`);
  }

  const bones: Vec3[] = new Array(20);
  for (let i = 0; i < 20; i++) {
    bones[i] = safeNormalize(sub(landmarks[V2_IDX[i]], landmarks[V1_IDX[i]]));
  }

  const angles = new Float32Array(LEGACY_DIM);
  for (let i = 0; i < LEGACY_DIM; i++) {
    let d = dot(bones[COMPARE_V1[i]], bones[COMPARE_V2[i]]);
    if (d > 1) d = 1;
    if (d < -1) d = -1;
    angles[i] = (Math.acos(d) * 180) / Math.PI;
  }
  return angles;
}

export function extractEnhanced94Features(landmarks: HandLandmarks): Float32Array {
  if (landmarks.length !== 21) {
    throw new Error(`Expected 21 landmarks, got ${landmarks.length}`);
  }

  const out = new Float32Array(ENHANCED_DIM);
  let offset = 0;

  // 1. 15 joint angles normalized to [0, 1]
  const anglesDeg = extractLegacy15Features(landmarks);
  for (let i = 0; i < LEGACY_DIM; i++) {
    out[offset++] = anglesDeg[i] / 180.0;
  }

  // 2. Palm normal vector (front vs back of hand)
  const vIndex = sub(landmarks[5], landmarks[0]);
  const vPinky = sub(landmarks[17], landmarks[0]);
  const palmNormal = safeNormalize(cross(vIndex, vPinky));
  out[offset++] = palmNormal[0];
  out[offset++] = palmNormal[1];
  out[offset++] = palmNormal[2];

  // 3. Hand orientation basis vectors (up & across)
  const handUp = safeNormalize(sub(landmarks[9], landmarks[0]));
  out[offset++] = handUp[0];
  out[offset++] = handUp[1];
  out[offset++] = handUp[2];

  const handAcross = safeNormalize(sub(landmarks[17], landmarks[5]));
  out[offset++] = handAcross[0];
  out[offset++] = handAcross[1];
  out[offset++] = handAcross[2];

  // Scale reference: wrist(0) -> middle MCP(9)
  let palmScale = norm(sub(landmarks[9], landmarks[0]));
  if (palmScale < EPS) palmScale = 1.0;

  // 4. Normalized 3D relative coordinates for landmarks 1..20 (60 dims)
  const wrist = landmarks[0];
  for (let i = 1; i < 21; i++) {
    const rel = sub(landmarks[i], wrist);
    out[offset++] = rel[0] / palmScale;
    out[offset++] = rel[1] / palmScale;
    out[offset++] = rel[2] / palmScale;
  }

  // 5. Pairwise fingertip distances (10 dims)
  for (let i = 0; i < FINGERTIP_INDICES.length; i++) {
    for (let j = i + 1; j < FINGERTIP_INDICES.length; j++) {
      const dist = norm(sub(landmarks[FINGERTIP_INDICES[i]], landmarks[FINGERTIP_INDICES[j]]));
      out[offset++] = dist / palmScale;
    }
  }

  return out;
}

/** Mirror X coordinates across x=0.5 so left-hand landmarks match right-hand geometry. */
export function mirrorLandmarksX(landmarks: HandLandmarks): HandLandmarks {
  return landmarks.map(([x, y, z]) => [1 - x, y, z]);
}

/** Compute mean L2 displacement between two consecutive landmark frames (for Velocity Gate). */
export function computeHandVelocity(prev: HandLandmarks | null, curr: HandLandmarks): number {
  if (!prev || prev.length !== 21 || curr.length !== 21) return 0;
  let total = 0;
  for (let i = 0; i < 21; i++) {
    total += norm(sub(curr[i], prev[i]));
  }
  return total / 21;
}
