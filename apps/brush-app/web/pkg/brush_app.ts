import * as THREE from 'three';

const SH_C0 = 0.28209479177387814;

export enum UiMode {
  Default = 0,
  FullScreenSplat = 1,
  EmbeddedViewer = 2,
}

export class CameraSettings {
  background?: THREE.Vector3;
  speed_scale?: number;
  min_focus_distance?: number;
  max_focus_distance?: number;
  min_pitch?: number;
  max_pitch?: number;
  min_yaw?: number;
  max_yaw?: number;
  splat_scale?: number;
  grid_enabled?: boolean;

  constructor(
    background?: THREE.Vector3,
    speed_scale?: number,
    min_focus_distance?: number,
    max_focus_distance?: number,
    min_pitch?: number,
    max_pitch?: number,
    min_yaw?: number,
    max_yaw?: number,
    splat_scale?: number,
    grid_enabled?: boolean,
  ) {
    this.background = background;
    this.speed_scale = speed_scale;
    this.min_focus_distance = min_focus_distance;
    this.max_focus_distance = max_focus_distance;
    this.min_pitch = min_pitch;
    this.max_pitch = max_pitch;
    this.min_yaw = min_yaw;
    this.max_yaw = max_yaw;
    this.splat_scale = splat_scale;
    this.grid_enabled = grid_enabled;
  }
}

interface SplatCloud {
  name: string;
  count: number;
  shDegree: number;
  format: string;
  positions: Float32Array; // [count * 3]
  colors: Float32Array;    // [count * 3] RGB 0..1
  opacities: Float32Array; // [count] 0..1
  scales: Float32Array;    // [count] isotropic effective radius
  boundsMin: THREE.Vector3;
  boundsMax: THREE.Vector3;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function computeBounds(positions: Float32Array, count: number): {
  min: THREE.Vector3;
  max: THREE.Vector3;
} {
  const min = new THREE.Vector3(Infinity, Infinity, Infinity);
  const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (x < min.x) min.x = x;
    if (y < min.y) min.y = y;
    if (z < min.z) min.z = z;
    if (x > max.x) max.x = x;
    if (y > max.y) max.y = y;
    if (z > max.z) max.z = z;
  }
  if (!Number.isFinite(min.x)) {
    min.set(-1, -1, -1);
    max.set(1, 1, 1);
  }
  return { min, max };
}

function parsePlyBuffer(buffer: ArrayBuffer, name: string): SplatCloud {
  const bytes = new Uint8Array(buffer);
  const decoder = new TextDecoder('ascii');
  // Scan header up to 64KB
  const headerSlice = decoder.decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
  const endMarker = 'end_header';
  const endIdx = headerSlice.indexOf(endMarker);
  if (endIdx === -1) {
    throw new Error('Invalid PLY file: missing end_header');
  }
  let dataStart = endIdx + endMarker.length;
  if (bytes[dataStart] === 0x0d && bytes[dataStart + 1] === 0x0a) dataStart += 2;
  else if (bytes[dataStart] === 0x0a || bytes[dataStart] === 0x0d) dataStart += 1;

  const headerLines = headerSlice.slice(0, endIdx).split(/\r?\n/);
  let format = 'binary_little_endian';
  let vertexCount = 0;
  let inVertexElement = false;
  const props: Array<{ name: string; type: string; offset: number; size: number }> = [];
  let stride = 0;

  const typeSize = (t: string): number => {
    switch (t) {
      case 'char':
      case 'int8':
      case 'uchar':
      case 'uint8':
        return 1;
      case 'short':
      case 'int16':
      case 'ushort':
      case 'uint16':
        return 2;
      case 'int':
      case 'int32':
      case 'uint':
      case 'uint32':
      case 'float':
      case 'float32':
        return 4;
      case 'double':
      case 'float64':
        return 8;
      default:
        return 4;
    }
  };

  for (const rawLine of headerLines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('comment')) continue;
    const parts = line.split(/\s+/);
    if (parts[0] === 'format') {
      format = parts[1];
    } else if (parts[0] === 'element') {
      inVertexElement = parts[1] === 'vertex';
      if (inVertexElement) {
        vertexCount = parseInt(parts[2], 10);
      }
    } else if (parts[0] === 'property' && inVertexElement && parts[1] !== 'list') {
      const pType = parts[1];
      const pName = parts[2];
      const sz = typeSize(pType);
      props.push({ name: pName, type: pType, offset: stride, size: sz });
      stride += sz;
    }
  }

  if (vertexCount <= 0) {
    throw new Error('PLY file contains 0 vertices');
  }

  const propMap = new Map<string, { type: string; offset: number; index: number }>();
  props.forEach((p, idx) => propMap.set(p.name, { type: p.type, offset: p.offset, index: idx }));

  const hasSH = propMap.has('f_dc_0') && propMap.has('f_dc_1') && propMap.has('f_dc_2');
  const hasRGB = propMap.has('red') && propMap.has('green') && propMap.has('blue');
  const hasScale = propMap.has('scale_0') && propMap.has('scale_1') && propMap.has('scale_2');
  const hasOpacity = propMap.has('opacity');
  const hasAlpha = propMap.has('alpha');

  let shRestCount = 0;
  for (const p of props) {
    if (p.name.startsWith('f_rest_')) shRestCount++;
  }
  const totalShCoeffs = (hasSH ? 1 : 0) + Math.floor(shRestCount / 3);
  const shDegree = totalShCoeffs >= 16 ? 3 : totalShCoeffs >= 9 ? 2 : totalShCoeffs >= 4 ? 1 : 0;

  // Cap at 500k splats for responsive WebGL rendering in browser
  const maxSplats = 500_000;
  const step = vertexCount > maxSplats ? Math.ceil(vertexCount / maxSplats) : 1;
  const count = Math.ceil(vertexCount / step);

  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const opacities = new Float32Array(count);
  const scales = new Float32Array(count);

  if (format === 'ascii') {
    const body = new TextDecoder('utf-8').decode(bytes.subarray(dataStart));
    const lines = body.split(/\r?\n/);
    const ix = propMap.get('x')?.index ?? 0;
    const iy = propMap.get('y')?.index ?? 1;
    const iz = propMap.get('z')?.index ?? 2;
    const idc0 = propMap.get('f_dc_0')?.index;
    const idc1 = propMap.get('f_dc_1')?.index;
    const idc2 = propMap.get('f_dc_2')?.index;
    const ir = propMap.get('red')?.index;
    const ig = propMap.get('green')?.index;
    const ib = propMap.get('blue')?.index;
    const ia = propMap.get('alpha')?.index;
    const iop = propMap.get('opacity')?.index;
    const is0 = propMap.get('scale_0')?.index;
    const is1 = propMap.get('scale_1')?.index;
    const is2 = propMap.get('scale_2')?.index;

    let out = 0;
    for (let i = 0; i < vertexCount && i < lines.length && out < count; i += step) {
      const cols = lines[i].trim().split(/\s+/);
      if (cols.length < 3) continue;
      positions[out * 3] = parseFloat(cols[ix]) || 0;
      positions[out * 3 + 1] = -(parseFloat(cols[iy]) || 0);
      positions[out * 3 + 2] = -(parseFloat(cols[iz]) || 0);

      if (hasSH && idc0 !== undefined && idc1 !== undefined && idc2 !== undefined) {
        colors[out * 3] = clamp(0.5 + SH_C0 * parseFloat(cols[idc0]), 0, 1);
        colors[out * 3 + 1] = clamp(0.5 + SH_C0 * parseFloat(cols[idc1]), 0, 1);
        colors[out * 3 + 2] = clamp(0.5 + SH_C0 * parseFloat(cols[idc2]), 0, 1);
      } else if (hasRGB && ir !== undefined && ig !== undefined && ib !== undefined) {
        const r = parseFloat(cols[ir]);
        const g = parseFloat(cols[ig]);
        const b = parseFloat(cols[ib]);
        const norm = r > 1 || g > 1 || b > 1 ? 255 : 1;
        colors[out * 3] = clamp(r / norm, 0, 1);
        colors[out * 3 + 1] = clamp(g / norm, 0, 1);
        colors[out * 3 + 2] = clamp(b / norm, 0, 1);
      } else {
        colors[out * 3] = 0.72;
        colors[out * 3 + 1] = 0.82;
        colors[out * 3 + 2] = 0.95;
      }

      if (hasOpacity && iop !== undefined) {
        opacities[out] = sigmoid(parseFloat(cols[iop]));
      } else if (hasAlpha && ia !== undefined) {
        const a = parseFloat(cols[ia]);
        opacities[out] = clamp(a > 1 ? a / 255 : a, 0.05, 1);
      } else {
        opacities[out] = 0.92;
      }

      if (hasScale && is0 !== undefined && is1 !== undefined && is2 !== undefined) {
        const avgLog = (parseFloat(cols[is0]) + parseFloat(cols[is1]) + parseFloat(cols[is2])) / 3;
        scales[out] = clamp(Math.exp(avgLog), 0.002, 0.5);
      } else {
        scales[out] = 0.025;
      }
      out++;
    }
  } else {
    const littleEndian = format !== 'binary_big_endian';
    const view = new DataView(buffer, dataStart);
    const readVal = (base: number, prop: { type: string; offset: number }): number => {
      const off = base + prop.offset;
      switch (prop.type) {
        case 'float':
        case 'float32':
          return view.getFloat32(off, littleEndian);
        case 'double':
        case 'float64':
          return view.getFloat64(off, littleEndian);
        case 'uchar':
        case 'uint8':
          return view.getUint8(off);
        case 'char':
        case 'int8':
          return view.getInt8(off);
        case 'ushort':
        case 'uint16':
          return view.getUint16(off, littleEndian);
        case 'short':
        case 'int16':
          return view.getInt16(off, littleEndian);
        case 'uint':
        case 'uint32':
          return view.getUint32(off, littleEndian);
        case 'int':
        case 'int32':
          return view.getInt32(off, littleEndian);
        default:
          return view.getFloat32(off, littleEndian);
      }
    };

    const px = propMap.get('x')!;
    const py = propMap.get('y')!;
    const pz = propMap.get('z')!;
    const pdc0 = propMap.get('f_dc_0');
    const pdc1 = propMap.get('f_dc_1');
    const pdc2 = propMap.get('f_dc_2');
    const pr = propMap.get('red');
    const pg = propMap.get('green');
    const pb = propMap.get('blue');
    const pa = propMap.get('alpha');
    const pop = propMap.get('opacity');
    const ps0 = propMap.get('scale_0');
    const ps1 = propMap.get('scale_1');
    const ps2 = propMap.get('scale_2');

    let out = 0;
    for (let i = 0; i < vertexCount && out < count; i += step) {
      const base = i * stride;
      if (base + stride > view.byteLength) break;
      positions[out * 3] = readVal(base, px);
      // Convert COLMAP/3DGS Y-down to Three.js Y-up
      positions[out * 3 + 1] = -readVal(base, py);
      positions[out * 3 + 2] = -readVal(base, pz);

      if (hasSH && pdc0 && pdc1 && pdc2) {
        colors[out * 3] = clamp(0.5 + SH_C0 * readVal(base, pdc0), 0, 1);
        colors[out * 3 + 1] = clamp(0.5 + SH_C0 * readVal(base, pdc1), 0, 1);
        colors[out * 3 + 2] = clamp(0.5 + SH_C0 * readVal(base, pdc2), 0, 1);
      } else if (hasRGB && pr && pg && pb) {
        const r = readVal(base, pr);
        const g = readVal(base, pg);
        const b = readVal(base, pb);
        const isByte = pr.type === 'uchar' || pr.type === 'uint8';
        colors[out * 3] = clamp(isByte ? r / 255 : r, 0, 1);
        colors[out * 3 + 1] = clamp(isByte ? g / 255 : g, 0, 1);
        colors[out * 3 + 2] = clamp(isByte ? b / 255 : b, 0, 1);
      } else {
        colors[out * 3] = 0.72;
        colors[out * 3 + 1] = 0.82;
        colors[out * 3 + 2] = 0.95;
      }

      if (hasOpacity && pop) {
        opacities[out] = sigmoid(readVal(base, pop));
      } else if (hasAlpha && pa) {
        const a = readVal(base, pa);
        const isByte = pa.type === 'uchar' || pa.type === 'uint8';
        opacities[out] = clamp(isByte ? a / 255 : a, 0.08, 1);
      } else {
        opacities[out] = 0.92;
      }

      if (hasScale && ps0 && ps1 && ps2) {
        const avgLog = (readVal(base, ps0) + readVal(base, ps1) + readVal(base, ps2)) / 3;
        scales[out] = clamp(Math.exp(avgLog), 0.002, 0.5);
      } else {
        scales[out] = 0.025;
      }
      out++;
    }
  }

  const { min, max } = computeBounds(positions, count);
  return {
    name,
    count,
    shDegree,
    format: hasSH ? '3DGS PLY' : 'Point Cloud PLY',
    positions,
    colors,
    opacities,
    scales,
    boundsMin: min,
    boundsMax: max,
  };
}

function parseSplatBuffer(buffer: ArrayBuffer, name: string): SplatCloud {
  const rowBytes = 32;
  const total = Math.floor(buffer.byteLength / rowBytes);
  if (total <= 0) throw new Error('Empty .splat file');

  const maxSplats = 500_000;
  const step = total > maxSplats ? Math.ceil(total / maxSplats) : 1;
  const count = Math.ceil(total / step);

  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);

  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const opacities = new Float32Array(count);
  const scales = new Float32Array(count);

  let out = 0;
  for (let i = 0; i < total && out < count; i += step) {
    const fBase = i * 8;
    const bBase = i * 32;
    positions[out * 3] = f32[fBase];
    positions[out * 3 + 1] = -f32[fBase + 1];
    positions[out * 3 + 2] = -f32[fBase + 2];

    const sx = f32[fBase + 3];
    const sy = f32[fBase + 4];
    const sz = f32[fBase + 5];
    scales[out] = clamp((sx + sy + sz) / 3, 0.002, 0.5);

    colors[out * 3] = u8[bBase + 24] / 255;
    colors[out * 3 + 1] = u8[bBase + 25] / 255;
    colors[out * 3 + 2] = u8[bBase + 26] / 255;
    opacities[out] = u8[bBase + 27] / 255;
    out++;
  }

  const { min, max } = computeBounds(positions, count);
  return {
    name,
    count,
    shDegree: 0,
    format: 'SPLAT',
    positions,
    colors,
    opacities,
    scales,
    boundsMin: min,
    boundsMax: max,
  };
}

/**
 * Generates a rich procedural 3D Gaussian Splat demo scene so the Brush viewer
 * opens immediately with an interactive multi-object Gaussian splat cloud.
 */
function createDemoSplatCloud(): SplatCloud {
  const count = 24_000;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const opacities = new Float32Array(count);
  const scales = new Float32Array(count);

  // Deterministic PRNG (Mulberry32)
  let seed = 0x517cc1b7;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  let idx = 0;

  // 1. Central sculpted Gaussian Torus Knot (14,000 splats)
  const knotCount = 14_000;
  for (let i = 0; i < knotCount; i++) {
    const u = (i / knotCount) * Math.PI * 2 + (rand() - 0.5) * 0.01;
    const p = 2;
    const q = 3;
    const rMain = 0.68 + 0.25 * Math.cos(q * u);
    const cx = rMain * Math.cos(p * u);
    const cy = 0.32 * Math.sin(q * u) + 0.08;
    const cz = rMain * Math.sin(p * u);

    // Local cross-section offset
    const tubeAngle = rand() * Math.PI * 2;
    const tubeR = 0.14 + Math.abs(gauss()) * 0.035;
    const nx = Math.cos(p * u) * Math.cos(tubeAngle) - Math.sin(p * u) * Math.sin(tubeAngle) * 0.4;
    const ny = Math.sin(tubeAngle);
    const nz = Math.sin(p * u) * Math.cos(tubeAngle) + Math.cos(p * u) * Math.sin(tubeAngle) * 0.4;

    positions[idx * 3] = cx + nx * tubeR;
    positions[idx * 3 + 1] = cy + ny * tubeR;
    positions[idx * 3 + 2] = cz + nz * tubeR;

    // Iridescent studio shading along the knot parameter + elevation
    const phase = u / (Math.PI * 2);
    const highlight = clamp(0.55 + 0.45 * ny, 0.2, 1.0);
    const r = clamp((0.35 + 0.58 * Math.sin(phase * Math.PI * 2 + 0.2)) * highlight + 0.12, 0.06, 0.98);
    const g = clamp((0.46 + 0.42 * Math.sin(phase * Math.PI * 2 + 2.3)) * highlight + 0.14, 0.08, 0.96);
    const b = clamp((0.68 + 0.32 * Math.sin(phase * Math.PI * 2 + 4.2)) * highlight + 0.15, 0.15, 1.0);

    colors[idx * 3] = r;
    colors[idx * 3 + 1] = g;
    colors[idx * 3 + 2] = b;
    opacities[idx] = clamp(0.75 + rand() * 0.22, 0.2, 0.98);
    scales[idx] = 0.022 + rand() * 0.018;
    idx++;
  }

  // 2. Concentric Studio Pedestal Disk (6,000 splats)
  const diskCount = 6_000;
  for (let i = 0; i < diskCount; i++) {
    const angle = rand() * Math.PI * 2;
    const rad = Math.sqrt(rand()) * 1.45;
    const thickness = (rand() - 0.5) * 0.045;
    positions[idx * 3] = Math.cos(angle) * rad;
    positions[idx * 3 + 1] = thickness - 0.58;
    positions[idx * 3 + 2] = Math.sin(angle) * rad;

    const ring = 0.5 + 0.5 * Math.cos(rad * 12.0);
    const edgeFade = clamp(1.0 - (rad / 1.45) * 0.55, 0.25, 1.0);
    colors[idx * 3] = (0.18 + 0.12 * ring) * edgeFade;
    colors[idx * 3 + 1] = (0.21 + 0.14 * ring) * edgeFade;
    colors[idx * 3 + 2] = (0.26 + 0.18 * ring) * edgeFade;
    opacities[idx] = 0.42 + 0.35 * edgeFade;
    scales[idx] = 0.026 + rand() * 0.02;
    idx++;
  }

  // 3. Orbiting Gaussian Accent Spheres (4,000 splats)
  const orbSpecs = [
    { pos: new THREE.Vector3(1.08, 0.32, 0.52), r: 0.21, col: [0.96, 0.52, 0.32] },
    { pos: new THREE.Vector3(-1.05, -0.1, 0.68), r: 0.17, col: [0.28, 0.85, 0.76] },
    { pos: new THREE.Vector3(0.18, 0.72, -0.88), r: 0.15, col: [0.58, 0.62, 0.98] },
  ];
  const remaining = count - idx;
  for (let i = 0; i < remaining; i++) {
    const spec = orbSpecs[i % orbSpecs.length];
    const theta = rand() * Math.PI * 2;
    const phi = Math.acos(2 * rand() - 1);
    const rr = spec.r * Math.cbrt(0.55 + 0.45 * rand());
    const dx = Math.sin(phi) * Math.cos(theta);
    const dy = Math.cos(phi);
    const dz = Math.sin(phi) * Math.sin(theta);

    positions[idx * 3] = spec.pos.x + dx * rr;
    positions[idx * 3 + 1] = spec.pos.y + dy * rr;
    positions[idx * 3 + 2] = spec.pos.z + dz * rr;

    const shade = clamp(0.65 + 0.35 * (dy * 0.7 + dx * 0.3), 0.3, 1.1);
    colors[idx * 3] = clamp(spec.col[0] * shade, 0, 1);
    colors[idx * 3 + 1] = clamp(spec.col[1] * shade, 0, 1);
    colors[idx * 3 + 2] = clamp(spec.col[2] * shade, 0, 1);
    opacities[idx] = 0.7 + rand() * 0.28;
    scales[idx] = 0.018 + rand() * 0.014;
    idx++;
  }

  const { min, max } = computeBounds(positions, count);
  return {
    name: 'Demo Gaussian Scene',
    count,
    shDegree: 0,
    format: 'Procedural 3DGS',
    positions,
    colors,
    opacities,
    scales,
    boundsMin: min,
    boundsMax: max,
  };
}

const VERTEX_SHADER = /* glsl */ `
  attribute vec3 aColor;
  attribute float aOpacity;
  attribute float aScale;

  uniform float uSplatScale;
  uniform float uFocalY;
  uniform float uDpr;

  varying vec3 vColor;
  varying float vOpacity;

  void main() {
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPos;

    float depth = max(0.05, -mvPos.z);
    float radiusPx = (aScale * uSplatScale * uFocalY) / depth;
    gl_PointSize = clamp(radiusPx * 2.4 * uDpr, 1.5, 96.0);

    vColor = aColor;
    vOpacity = aOpacity;
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vOpacity;

  void main() {
    vec2 coord = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(coord, coord);
    if (r2 > 1.0) discard;

    // Smooth Gaussian kernel falloff
    float gaussian = exp(-2.8 * r2) * (1.0 - r2);
    float alpha = clamp(vOpacity * gaussian, 0.0, 1.0);
    if (alpha < 0.008) discard;

    gl_FragColor = vec4(vColor * alpha, alpha);
  }
`;

const activeApps = new WeakMap<HTMLCanvasElement, EmbeddedApp>();

export class EmbeddedApp {
  private canvas: HTMLCanvasElement | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private gridHelper: THREE.GridHelper | null = null;
  private points: THREE.Points | null = null;
  private material: THREE.ShaderMaterial | null = null;

  private cloud: SplatCloud | null = null;
  private uiMode: UiMode = UiMode.Default;

  // Camera orbit state
  private focalPoint = new THREE.Vector3(0, 0.55, 0);
  private focusDistance = 2.8;
  private yaw = 0.55;
  private pitch = 0.32;
  private fovDeg = 55;
  private speedScale = 1.0;
  private splatScale = 1.0;
  private gridEnabled = true;
  private bgColor = new THREE.Color(0x0b0c10);

  private minFocusDistance = 0.15;
  private maxFocusDistance = 80.0;
  private minPitch = -Math.PI / 2 + 0.02;
  private maxPitch = Math.PI / 2 - 0.02;
  private minYaw = -Infinity;
  private maxYaw = Infinity;

  // Interaction state
  private pointerDown = false;
  private pointerButton = 0;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private keysPressed = new Set<string>();
  private lastSortDir = new THREE.Vector3(0, 0, 0);
  private frameId = 0;
  private disposed = false;
  private lastFrameTime = performance.now();
  private fpsSamples: number[] = [];

  // UI Overlay elements
  private overlayRoot: HTMLDivElement | null = null;
  private sidebarEl: HTMLDivElement | null = null;
  private topBarEl: HTMLDivElement | null = null;
  private urlModalEl: HTMLDivElement | null = null;
  private statusEl: HTMLSpanElement | null = null;
  private statSplatsEl: HTMLSpanElement | null = null;
  private statShEl: HTMLSpanElement | null = null;
  private statFormatEl: HTMLSpanElement | null = null;
  private statFpsEl: HTMLSpanElement | null = null;
  private hintEl: HTMLDivElement | null = null;
  private fileInputEl: HTMLInputElement | null = null;
  private fovSliderEl: HTMLInputElement | null = null;
  private fovValEl: HTMLSpanElement | null = null;
  private scaleSliderEl: HTMLInputElement | null = null;
  private scaleValEl: HTMLSpanElement | null = null;
  private gridToggleEl: HTMLInputElement | null = null;

  private cleanupListeners: Array<() => void> = [];

  constructor() {}

  async start(canvas: HTMLCanvasElement): Promise<void> {
    const existing = activeApps.get(canvas);
    if (existing && existing !== this) {
      existing.dispose();
    }
    activeApps.set(canvas, this);

    this.canvas = canvas;
    this.disposed = false;

    const renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(this.bgColor, 1);
    this.renderer = renderer;

    const scene = new THREE.Scene();
    this.scene = scene;

    const width = Math.max(1, canvas.clientWidth || window.innerWidth);
    const height = Math.max(1, canvas.clientHeight || window.innerHeight);
    renderer.setSize(width, height, false);

    const camera = new THREE.PerspectiveCamera(this.fovDeg, width / height, 0.02, 400);
    this.camera = camera;

    const grid = new THREE.GridHelper(12, 24, 0x3b4458, 0x202531);
    grid.position.y = -0.62;
    grid.visible = this.gridEnabled;
    scene.add(grid);
    this.gridHelper = grid;

    this.mountOverlayUI();
    this.bindEvents();
    this.updateCameraTransform();

    // Load default demo Gaussian splat cloud if no URL was queued yet
    if (!this.cloud) {
      this.setCloud(createDemoSplatCloud(), false);
    }

    this.lastFrameTime = performance.now();
    this.loop();
  }

  load_url(url: string): void {
    const trimmed = url.trim();
    if (!trimmed) return;
    this.setStatus(`Loading ${trimmed}…`);

    fetch(trimmed)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} (${res.statusText})`);
        }
        const buf = await res.arrayBuffer();
        const fileName = trimmed.split('/').pop()?.split('?')[0] || trimmed;
        this.loadBuffer(buf, fileName);
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        this.setStatus(`Failed to load URL: ${msg}`, true);
      });
  }

  set_cam_settings(settings: CameraSettings): void {
    if (settings.background) {
      this.bgColor.setRGB(
        clamp(settings.background.x, 0, 1),
        clamp(settings.background.y, 0, 1),
        clamp(settings.background.z, 0, 1),
      );
      this.renderer?.setClearColor(this.bgColor, 1);
    }
    if (settings.speed_scale !== undefined) this.speedScale = settings.speed_scale;
    if (settings.min_focus_distance !== undefined) this.minFocusDistance = settings.min_focus_distance;
    if (settings.max_focus_distance !== undefined) this.maxFocusDistance = settings.max_focus_distance;
    if (settings.min_pitch !== undefined) this.minPitch = settings.min_pitch;
    if (settings.max_pitch !== undefined) this.maxPitch = settings.max_pitch;
    if (settings.min_yaw !== undefined) this.minYaw = settings.min_yaw;
    if (settings.max_yaw !== undefined) this.maxYaw = settings.max_yaw;
    if (settings.splat_scale !== undefined) {
      this.splatScale = settings.splat_scale;
      if (this.material) this.material.uniforms.uSplatScale.value = this.splatScale;
      if (this.scaleSliderEl) this.scaleSliderEl.value = String(this.splatScale);
      if (this.scaleValEl) this.scaleValEl.textContent = `${this.splatScale.toFixed(2)}x`;
    }
    if (settings.grid_enabled !== undefined) {
      this.gridEnabled = settings.grid_enabled;
      if (this.gridHelper) this.gridHelper.visible = this.gridEnabled;
      if (this.gridToggleEl) this.gridToggleEl.checked = this.gridEnabled;
    }
    this.focusDistance = clamp(this.focusDistance, this.minFocusDistance, this.maxFocusDistance);
    this.pitch = clamp(this.pitch, this.minPitch, this.maxPitch);
    this.yaw = clamp(this.yaw, this.minYaw, this.maxYaw);
    this.updateCameraTransform();
  }

  set_cam_fov(fov: number): void {
    this.fovDeg = clamp(fov, 15, 120);
    if (this.camera) {
      this.camera.fov = this.fovDeg;
      this.camera.updateProjectionMatrix();
    }
    if (this.fovSliderEl) this.fovSliderEl.value = String(Math.round(this.fovDeg));
    if (this.fovValEl) this.fovValEl.textContent = `${Math.round(this.fovDeg)}°`;
  }

  set_cam_transform(position: THREE.Vector3, rotation_euler: THREE.Vector3): void {
    const euler = new THREE.Euler(rotation_euler.x, rotation_euler.y, rotation_euler.z, 'XYZ');
    const dir = new THREE.Vector3(0, 0, -1).applyEuler(euler).normalize();
    this.focalPoint.copy(position).addScaledVector(dir, this.focusDistance);
    this.yaw = Math.atan2(-dir.x, -dir.z);
    this.pitch = Math.asin(clamp(-dir.y, -0.999, 0.999));
    this.updateCameraTransform();
  }

  set_focal_point(
    focal_point: THREE.Vector3,
    focus_distance: number,
    rotation_euler: THREE.Vector3,
  ): void {
    this.focalPoint.set(focal_point.x, focal_point.y, focal_point.z);
    this.focusDistance = clamp(focus_distance, this.minFocusDistance, this.maxFocusDistance);
    if (rotation_euler.x !== 0 || rotation_euler.y !== 0 || rotation_euler.z !== 0) {
      this.pitch = clamp(rotation_euler.x, this.minPitch, this.maxPitch);
      this.yaw = clamp(rotation_euler.y, this.minYaw, this.maxYaw);
    }
    this.updateCameraTransform();
  }

  set_ui_mode(mode: UiMode): void {
    this.uiMode = mode;
    this.syncUiVisibility();
  }

  dispose(): void {
    this.disposed = true;
    if (this.frameId) cancelAnimationFrame(this.frameId);
    for (const fn of this.cleanupListeners) fn();
    this.cleanupListeners = [];
    if (this.points) {
      this.points.geometry.dispose();
      this.material?.dispose();
    }
    this.renderer?.dispose();
    this.overlayRoot?.remove();
    this.overlayRoot = null;
    if (this.canvas && activeApps.get(this.canvas) === this) {
      activeApps.delete(this.canvas);
    }
  }

  private loadBuffer(buffer: ArrayBuffer, fileName: string): void {
    try {
      const lower = fileName.toLowerCase();
      const cloud = lower.endsWith('.splat')
        ? parseSplatBuffer(buffer, fileName)
        : parsePlyBuffer(buffer, fileName);
      this.setCloud(cloud, true);
      this.setStatus(`Loaded ${fileName}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setStatus(`Parse error: ${msg}`, true);
    }
  }

  private setCloud(cloud: SplatCloud, fitCamera: boolean): void {
    this.cloud = cloud;
    if (!this.scene) return;

    if (this.points) {
      this.scene.remove(this.points);
      this.points.geometry.dispose();
      this.material?.dispose();
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(cloud.positions.slice(), 3));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(cloud.colors.slice(), 3));
    geometry.setAttribute('aOpacity', new THREE.BufferAttribute(cloud.opacities.slice(), 1));
    geometry.setAttribute('aScale', new THREE.BufferAttribute(cloud.scales.slice(), 1));

    const height = this.canvas?.clientHeight || window.innerHeight;
    const focalY = height / (2 * Math.tan(THREE.MathUtils.degToRad(this.fovDeg) * 0.5));

    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms: {
        uSplatScale: { value: this.splatScale },
        uFocalY: { value: focalY },
        uDpr: { value: Math.min(window.devicePixelRatio || 1, 2) },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
    });

    this.material = material;
    this.points = new THREE.Points(geometry, material);
    this.points.frustumCulled = false;
    this.scene.add(this.points);

    if (fitCamera) {
      const center = new THREE.Vector3()
        .addVectors(cloud.boundsMin, cloud.boundsMax)
        .multiplyScalar(0.5);
      const size = new THREE.Vector3().subVectors(cloud.boundsMax, cloud.boundsMin).length();
      this.focalPoint.copy(center);
      this.focusDistance = clamp(Math.max(size * 0.85, 0.8), this.minFocusDistance, this.maxFocusDistance);
      this.updateCameraTransform();
    }

    this.lastSortDir.set(0, 0, 0);
    this.sortSplatsByDepth();
    this.updateStats();
  }

  private sortSplatsByDepth(): void {
    if (!this.cloud || !this.points || !this.camera) return;
    const { count, positions, colors, opacities, scales } = this.cloud;
    if (count === 0) return;

    const dir = new THREE.Vector3();
    this.camera.getWorldDirection(dir);
    if (dir.dot(this.lastSortDir) > 0.996) return;
    this.lastSortDir.copy(dir);

    const dx = dir.x;
    const dy = dir.y;
    const dz = dir.z;

    // 16-bit counting / bucket sort along view direction (fast O(N) back-to-front)
    const buckets = 2048;
    const depths = new Float32Array(count);
    let minD = Infinity;
    let maxD = -Infinity;

    for (let i = 0; i < count; i++) {
      const d = positions[i * 3] * dx + positions[i * 3 + 1] * dy + positions[i * 3 + 2] * dz;
      depths[i] = d;
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }

    const range = maxD - minD || 1;
    const invRange = (buckets - 1) / range;
    const counts = new Uint32Array(buckets);

    for (let i = 0; i < count; i++) {
      // Back-to-front: largest depth first (bucket 0 = farthest)
      const b = (buckets - 1) - Math.min(buckets - 1, Math.max(0, ((depths[i] - minD) * invRange) | 0));
      counts[b]++;
    }

    const offsets = new Uint32Array(buckets);
    let acc = 0;
    for (let b = 0; b < buckets; b++) {
      offsets[b] = acc;
      acc += counts[b];
    }

    const geom = this.points.geometry;
    const posAttr = geom.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = geom.getAttribute('aColor') as THREE.BufferAttribute;
    const opaAttr = geom.getAttribute('aOpacity') as THREE.BufferAttribute;
    const scaAttr = geom.getAttribute('aScale') as THREE.BufferAttribute;

    const outPos = posAttr.array as Float32Array;
    const outCol = colAttr.array as Float32Array;
    const outOpa = opaAttr.array as Float32Array;
    const outSca = scaAttr.array as Float32Array;

    for (let i = 0; i < count; i++) {
      const b = (buckets - 1) - Math.min(buckets - 1, Math.max(0, ((depths[i] - minD) * invRange) | 0));
      const dst = offsets[b]++;
      const src3 = i * 3;
      const dst3 = dst * 3;
      outPos[dst3] = positions[src3];
      outPos[dst3 + 1] = positions[src3 + 1];
      outPos[dst3 + 2] = positions[src3 + 2];
      outCol[dst3] = colors[src3];
      outCol[dst3 + 1] = colors[src3 + 1];
      outCol[dst3 + 2] = colors[src3 + 2];
      outOpa[dst] = opacities[i];
      outSca[dst] = scales[i];
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    opaAttr.needsUpdate = true;
    scaAttr.needsUpdate = true;
  }

  private updateCameraTransform(): void {
    if (!this.camera) return;
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);

    this.camera.position.set(
      this.focalPoint.x + this.focusDistance * cp * sy,
      this.focalPoint.y + this.focusDistance * sp,
      this.focalPoint.z + this.focusDistance * cp * cy,
    );
    this.camera.lookAt(this.focalPoint);
  }

  private handleResize(): void {
    if (!this.canvas || !this.renderer || !this.camera) return;
    const width = Math.max(1, this.canvas.clientWidth || window.innerWidth);
    const height = Math.max(1, this.canvas.clientHeight || window.innerHeight);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (this.material) {
      this.material.uniforms.uFocalY.value =
        height / (2 * Math.tan(THREE.MathUtils.degToRad(this.fovDeg) * 0.5));
      this.material.uniforms.uDpr.value = Math.min(window.devicePixelRatio || 1, 2);
    }
  }

  private loop = (): void => {
    if (this.disposed) return;
    this.frameId = requestAnimationFrame(this.loop);

    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;

    // Keyboard WASD / QE fly navigation
    if (this.keysPressed.size > 0 && this.camera) {
      const moveSpeed = Math.max(0.4, this.focusDistance * 0.75) * this.speedScale * dt;
      const forward = new THREE.Vector3();
      this.camera.getWorldDirection(forward);
      const right = new THREE.Vector3().crossVectors(forward, this.camera.up).normalize();
      const up = new THREE.Vector3(0, 1, 0);

      if (this.keysPressed.has('KeyW')) this.focalPoint.addScaledVector(forward, moveSpeed);
      if (this.keysPressed.has('KeyS')) this.focalPoint.addScaledVector(forward, -moveSpeed);
      if (this.keysPressed.has('KeyD')) this.focalPoint.addScaledVector(right, moveSpeed);
      if (this.keysPressed.has('KeyA')) this.focalPoint.addScaledVector(right, -moveSpeed);
      if (this.keysPressed.has('KeyE')) this.focalPoint.addScaledVector(up, moveSpeed);
      if (this.keysPressed.has('KeyQ')) this.focalPoint.addScaledVector(up, -moveSpeed);
      this.updateCameraTransform();
    }

    this.sortSplatsByDepth();
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }

    if (dt > 0) {
      this.fpsSamples.push(1 / dt);
      if (this.fpsSamples.length > 24) this.fpsSamples.shift();
      if (this.statFpsEl && this.fpsSamples.length % 8 === 0) {
        const avg = this.fpsSamples.reduce((a, b) => a + b, 0) / this.fpsSamples.length;
        this.statFpsEl.textContent = `${Math.round(avg)} fps`;
      }
    }
  };

  private bindEvents(): void {
    const canvas = this.canvas!;
    const add = <K extends keyof HTMLElementEventMap>(
      el: EventTarget,
      type: K | string,
      fn: EventListenerOrEventListenerObject,
      opts?: AddEventListenerOptions,
    ) => {
      el.addEventListener(type, fn, opts);
      this.cleanupListeners.push(() => el.removeEventListener(type, fn, opts));
    };

    const onResize = () => this.handleResize();
    add(window, 'resize', onResize);

    const onContextMenu = (e: Event) => e.preventDefault();
    add(canvas, 'contextmenu', onContextMenu);

    const onPointerDown = (ev: Event) => {
      const e = ev as PointerEvent;
      this.pointerDown = true;
      this.pointerButton = e.button;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    };
    add(canvas, 'pointerdown', onPointerDown);

    const onPointerUp = (ev: Event) => {
      const e = ev as PointerEvent;
      this.pointerDown = false;
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if capture already released
      }
    };
    add(canvas, 'pointerup', onPointerUp);

    const onPointerMove = (ev: Event) => {
      const e = ev as PointerEvent;
      if (!this.pointerDown || !this.camera) return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;

      const isPan = this.pointerButton === 2 || this.pointerButton === 1 || e.shiftKey;
      if (isPan) {
        const panScale = this.focusDistance * 0.0018 * this.speedScale;
        const forward = new THREE.Vector3();
        this.camera.getWorldDirection(forward);
        const right = new THREE.Vector3().crossVectors(forward, this.camera.up).normalize();
        const up = new THREE.Vector3().crossVectors(right, forward).normalize();
        this.focalPoint.addScaledVector(right, -dx * panScale);
        this.focalPoint.addScaledVector(up, dy * panScale);
      } else {
        const orbitScale = 0.006 * this.speedScale;
        this.yaw = clamp(this.yaw - dx * orbitScale, this.minYaw, this.maxYaw);
        this.pitch = clamp(this.pitch + dy * orbitScale, this.minPitch, this.maxPitch);
      }
      this.updateCameraTransform();
    };
    add(canvas, 'pointermove', onPointerMove);

    const onWheel = (ev: Event) => {
      const e = ev as WheelEvent;
      e.preventDefault();
      const factor = 1 + e.deltaY * 0.0012 * this.speedScale;
      this.focusDistance = clamp(
        this.focusDistance * factor,
        this.minFocusDistance,
        this.maxFocusDistance,
      );
      this.updateCameraTransform();
    };
    add(canvas, 'wheel', onWheel, { passive: false });

    const onKeyDown = (ev: Event) => {
      const e = ev as KeyboardEvent;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      if (e.code === 'KeyF' && !e.metaKey && !e.ctrlKey && !e.altKey) {
        if (this.uiMode === UiMode.Default) {
          this.set_ui_mode(UiMode.FullScreenSplat);
        } else if (this.uiMode === UiMode.FullScreenSplat) {
          this.set_ui_mode(UiMode.Default);
        }
        return;
      }
      this.keysPressed.add(e.code);
    };
    add(window, 'keydown', onKeyDown);

    const onKeyUp = (ev: Event) => {
      const e = ev as KeyboardEvent;
      this.keysPressed.delete(e.code);
    };
    add(window, 'keyup', onKeyUp);

    const onDragOver = (ev: Event) => {
      ev.preventDefault();
    };
    const onDrop = (ev: Event) => {
      const e = ev as DragEvent;
      e.preventDefault();
      const file = e.dataTransfer?.files?.[0];
      if (file) this.loadFile(file);
    };
    add(canvas, 'dragover', onDragOver);
    add(canvas, 'drop', onDrop);
  }

  private loadFile(file: File): void {
    this.setStatus(`Reading ${file.name}…`);
    file
      .arrayBuffer()
      .then((buf) => this.loadBuffer(buf, file.name))
      .catch((err) => {
        this.setStatus(`Failed to read file: ${String(err)}`, true);
      });
  }

  private setStatus(text: string, isError = false): void {
    if (!this.statusEl) return;
    this.statusEl.textContent = text;
    this.statusEl.style.color = isError ? '#ff7b7b' : '#9aa4b2';
  }

  private updateStats(): void {
    if (!this.cloud) return;
    if (this.statSplatsEl) this.statSplatsEl.textContent = this.cloud.count.toLocaleString();
    if (this.statShEl) this.statShEl.textContent = String(this.cloud.shDegree);
    if (this.statFormatEl) this.statFormatEl.textContent = this.cloud.format;
    this.setStatus(this.cloud.name);
  }

  private syncUiVisibility(): void {
    if (!this.overlayRoot || !this.sidebarEl || !this.topBarEl || !this.hintEl) return;
    if (this.uiMode === UiMode.EmbeddedViewer) {
      this.overlayRoot.style.display = 'none';
    } else if (this.uiMode === UiMode.FullScreenSplat) {
      this.overlayRoot.style.display = 'block';
      this.topBarEl.style.display = 'none';
      this.sidebarEl.style.display = 'none';
      this.hintEl.style.display = 'block';
    } else {
      this.overlayRoot.style.display = 'block';
      this.topBarEl.style.display = 'flex';
      this.sidebarEl.style.display = 'flex';
      this.hintEl.style.display = 'none';
    }
  }

  private mountOverlayUI(): void {
    const parent = this.canvas?.parentElement;
    if (!parent) return;
    if (getComputedStyle(parent).position === 'static') {
      parent.style.position = 'relative';
    }

    const overlay = document.createElement('div');
    overlay.style.cssText = `
      position: absolute; inset: 0; pointer-events: none;
      font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #e6e8ee; user-select: none;
    `;

    // Hidden file input
    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = '.ply,.splat';
    fileInput.style.display = 'none';
    fileInput.addEventListener('change', () => {
      const f = fileInput.files?.[0];
      if (f) this.loadFile(f);
      fileInput.value = '';
    });
    overlay.appendChild(fileInput);
    this.fileInputEl = fileInput;

    // Top bar matching Brush's egui Scene tab bar
    const topBar = document.createElement('div');
    topBar.style.cssText = `
      position: absolute; top: 10px; left: 10px; right: 278px;
      display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
      pointer-events: none;
    `;

    const makeBtn = (label: string, primary = false): HTMLButtonElement => {
      const btn = document.createElement('button');
      btn.textContent = label;
      btn.style.cssText = `
        pointer-events: auto; cursor: pointer;
        height: 28px; padding: 0 11px; border-radius: 4px;
        border: 1px solid ${primary ? '#4682b4' : '#303642'};
        background: ${primary ? '#4682b4' : 'rgba(24, 27, 34, 0.88)'};
        color: #f0f2f5; font-size: 12.5px; font-weight: 500;
      `;
      return btn;
    };

    const fileBtn = makeBtn('File (.ply / .splat)', true);
    fileBtn.addEventListener('click', () => fileInput.click());

    const urlBtn = makeBtn('URL', true);
    urlBtn.addEventListener('click', () => {
      if (this.urlModalEl) this.urlModalEl.style.display = 'flex';
    });

    const demoBtn = makeBtn('Reset Demo');
    demoBtn.addEventListener('click', () => {
      this.setCloud(createDemoSplatCloud(), true);
    });

    const fsBtn = makeBtn('Fullscreen (F)');
    fsBtn.addEventListener('click', () => {
      this.set_ui_mode(UiMode.FullScreenSplat);
    });

    const statusBadge = document.createElement('span');
    statusBadge.style.cssText = `
      pointer-events: auto; padding: 4px 10px; border-radius: 4px;
      background: rgba(18, 20, 26, 0.82); border: 1px solid #282d38;
      color: #9aa4b2; font-size: 12px; max-width: 320px;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    `;
    statusBadge.textContent = 'Brush WebGL Viewer';
    this.statusEl = statusBadge;

    topBar.append(fileBtn, urlBtn, demoBtn, fsBtn, statusBadge);
    overlay.appendChild(topBar);
    this.topBarEl = topBar;

    // Right inspector panel matching Brush's egui sidebar (Stats + Settings + Controls)
    const sidebar = document.createElement('div');
    sidebar.style.cssText = `
      position: absolute; top: 10px; right: 10px; bottom: 10px; width: 258px;
      pointer-events: auto; display: flex; flex-direction: column; gap: 10px;
      background: rgba(20, 22, 27, 0.9); border: 1px solid #2b303b;
      border-radius: 6px; padding: 12px; box-sizing: border-box;
      overflow-y: auto; backdrop-filter: blur(8px);
    `;

    const makeSectionTitle = (title: string) => {
      const h = document.createElement('div');
      h.textContent = title;
      h.style.cssText = `
        font-size: 11px; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.06em; color: #8c96a8;
        border-bottom: 1px solid #2a2f3a; padding-bottom: 4px; margin-top: 2px;
      `;
      return h;
    };

    const makeStatRow = (label: string): HTMLSpanElement => {
      const row = document.createElement('div');
      row.style.cssText = 'display: flex; justify-content: space-between; font-size: 12.5px;';
      const l = document.createElement('span');
      l.textContent = label;
      l.style.color = '#9aa4b2';
      const v = document.createElement('span');
      v.textContent = '—';
      v.style.cssText = 'color: #e6e8ee; font-variant-numeric: tabular-nums;';
      row.append(l, v);
      sidebar.appendChild(row);
      return v;
    };

    const header = document.createElement('div');
    header.style.cssText = 'display: flex; justify-content: space-between; align-items: baseline;';
    const brand = document.createElement('strong');
    brand.textContent = 'Brush';
    brand.style.cssText = 'font-size: 15px; color: #fff;';
    const modeTag = document.createElement('span');
    modeTag.textContent = 'WebGL 3DGS';
    modeTag.style.cssText = 'font-size: 11px; color: #6fa8dc;';
    header.append(brand, modeTag);
    sidebar.appendChild(header);

    sidebar.appendChild(makeSectionTitle('Model Stats'));
    this.statSplatsEl = makeStatRow('Splats');
    this.statShEl = makeStatRow('SH Degree');
    this.statFormatEl = makeStatRow('Format');
    this.statFpsEl = makeStatRow('Frame rate');

    sidebar.appendChild(makeSectionTitle('Viewport Settings'));

    // FOV Slider
    const makeSlider = (
      label: string,
      min: number,
      max: number,
      step: number,
      initial: number,
      formatVal: (v: number) => string,
      onChange: (v: number) => void,
    ) => {
      const wrap = document.createElement('div');
      wrap.style.cssText = 'display: flex; flex-direction: column; gap: 4px;';
      const row = document.createElement('div');
      row.style.cssText = 'display: flex; justify-content: space-between; font-size: 12px;';
      const l = document.createElement('span');
      l.textContent = label;
      l.style.color = '#9aa4b2';
      const val = document.createElement('span');
      val.textContent = formatVal(initial);
      row.append(l, val);
      const input = document.createElement('input');
      input.type = 'range';
      input.min = String(min);
      input.max = String(max);
      input.step = String(step);
      input.value = String(initial);
      input.style.cssText = 'width: 100%; accent-color: #4682b4; cursor: pointer;';
      input.addEventListener('input', () => {
        const num = parseFloat(input.value);
        val.textContent = formatVal(num);
        onChange(num);
      });
      wrap.append(row, input);
      sidebar.appendChild(wrap);
      return { input, val };
    };

    const fovCtrl = makeSlider(
      'Camera FOV',
      20,
      100,
      1,
      this.fovDeg,
      (v) => `${Math.round(v)}°`,
      (v) => this.set_cam_fov(v),
    );
    this.fovSliderEl = fovCtrl.input;
    this.fovValEl = fovCtrl.val;

    const scaleCtrl = makeSlider(
      'Splat Scale',
      0.2,
      2.5,
      0.05,
      this.splatScale,
      (v) => `${v.toFixed(2)}x`,
      (v) => {
        this.splatScale = v;
        if (this.material) this.material.uniforms.uSplatScale.value = v;
      },
    );
    this.scaleSliderEl = scaleCtrl.input;
    this.scaleValEl = scaleCtrl.val;

    // Grid checkbox
    const gridRow = document.createElement('label');
    gridRow.style.cssText =
      'display: flex; align-items: center; justify-content: space-between; font-size: 12.5px; color: #c8ccd6; cursor: pointer;';
    const gridText = document.createElement('span');
    gridText.textContent = 'Show Reference Grid';
    const gridCheck = document.createElement('input');
    gridCheck.type = 'checkbox';
    gridCheck.checked = this.gridEnabled;
    gridCheck.style.accentColor = '#4682b4';
    gridCheck.addEventListener('change', () => {
      this.gridEnabled = gridCheck.checked;
      if (this.gridHelper) this.gridHelper.visible = this.gridEnabled;
    });
    gridRow.append(gridText, gridCheck);
    sidebar.appendChild(gridRow);
    this.gridToggleEl = gridCheck;

    // Reset camera button
    const resetCamBtn = makeBtn('Reset Camera');
    resetCamBtn.style.width = '100%';
    resetCamBtn.addEventListener('click', () => {
      this.yaw = 0.55;
      this.pitch = 0.32;
      if (this.cloud) {
        const center = new THREE.Vector3()
          .addVectors(this.cloud.boundsMin, this.cloud.boundsMax)
          .multiplyScalar(0.5);
        const size = new THREE.Vector3()
          .subVectors(this.cloud.boundsMax, this.cloud.boundsMin)
          .length();
        this.focalPoint.copy(center);
        this.focusDistance = clamp(Math.max(size * 0.85, 0.8), this.minFocusDistance, this.maxFocusDistance);
      } else {
        this.focalPoint.set(0, 0.55, 0);
        this.focusDistance = 2.8;
      }
      this.updateCameraTransform();
    });
    sidebar.appendChild(resetCamBtn);

    sidebar.appendChild(makeSectionTitle('Controls'));
    const controlsList = document.createElement('div');
    controlsList.style.cssText = 'font-size: 11.5px; color: #8c96a8; line-height: 1.65;';
    const shortcuts: Array<[string, string]> = [
      ['Left drag', 'Orbit camera'],
      ['Right / Shift+drag', 'Pan'],
      ['Scroll', 'Zoom'],
      ['W A S D / Q E', 'Fly camera'],
      ['F', 'Toggle fullscreen UI'],
      ['Drop .ply / .splat', 'Load scene'],
    ];
    for (const [keyText, desc] of shortcuts) {
      const line = document.createElement('div');
      const strong = document.createElement('strong');
      strong.style.color = '#cfd5e1';
      strong.textContent = keyText;
      line.append(strong, document.createTextNode(` — ${desc}`));
      controlsList.appendChild(line);
    }
    sidebar.appendChild(controlsList);

    overlay.appendChild(sidebar);
    this.sidebarEl = sidebar;

    // Fullscreen mode subtle hint
    const hint = document.createElement('div');
    hint.textContent = 'Press F to show UI';
    hint.style.cssText = `
      display: none; position: absolute; bottom: 14px; left: 50%;
      transform: translateX(-50%); padding: 5px 12px; border-radius: 4px;
      background: rgba(16, 18, 24, 0.72); border: 1px solid #2c3240;
      color: #a6b0c0; font-size: 12px; pointer-events: auto; cursor: pointer;
    `;
    hint.addEventListener('click', () => this.set_ui_mode(UiMode.Default));
    overlay.appendChild(hint);
    this.hintEl = hint;

    // Load from URL dialog (matching scene.rs)
    const modal = document.createElement('div');
    modal.style.cssText = `
      display: none; position: absolute; inset: 0; pointer-events: auto;
      background: rgba(0, 0, 0, 0.58); align-items: center; justify-content: center;
    `;
    const dialog = document.createElement('div');
    dialog.style.cssText = `
      width: min(380px, 90vw); background: #181b22; border: 1px solid #303642;
      border-radius: 6px; padding: 16px; display: flex; flex-direction: column; gap: 10px;
    `;
    const modalTitle = document.createElement('div');
    modalTitle.textContent = 'Load from URL';
    modalTitle.style.cssText = 'font-size: 14px; font-weight: 600; color: #fff;';
    const urlInput = document.createElement('input');
    urlInput.type = 'url';
    urlInput.placeholder = 'https://example.com/scene.ply';
    urlInput.style.cssText = `
      width: 100%; box-sizing: border-box; padding: 7px 9px; border-radius: 4px;
      border: 1px solid #343b4a; background: #0e1015; color: #f0f2f5; font-size: 13px;
    `;
    const modalBtns = document.createElement('div');
    modalBtns.style.cssText = 'display: flex; justify-content: flex-end; gap: 8px;';
    const cancelBtn = makeBtn('Cancel');
    const loadBtn = makeBtn('Load', true);

    const submitUrl = () => {
      const val = urlInput.value.trim();
      if (val) {
        modal.style.display = 'none';
        this.load_url(val);
      }
    };
    cancelBtn.addEventListener('click', () => {
      modal.style.display = 'none';
    });
    loadBtn.addEventListener('click', submitUrl);
    urlInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') submitUrl();
      if (e.key === 'Escape') modal.style.display = 'none';
    });
    modal.addEventListener('click', (e) => {
      if (e.target === modal) modal.style.display = 'none';
    });

    modalBtns.append(cancelBtn, loadBtn);
    dialog.append(modalTitle, urlInput, modalBtns);
    modal.appendChild(dialog);
    overlay.appendChild(modal);
    this.urlModalEl = modal;

    parent.appendChild(overlay);
    this.overlayRoot = overlay;
    this.syncUiVisibility();
  }
}
