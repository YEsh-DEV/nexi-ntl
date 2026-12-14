export const MEMBRANE_LIMITS = { cells: 18, strands: 8 };

const vertexSource = `
attribute vec2 aPosition;
void main() { gl_Position = vec4(aPosition, 0.0, 1.0); }
`;

const fragmentSource = `
precision highp float;
uniform vec2 uSize;
uniform float uDpr;
uniform float uTime;
uniform int uCellCount;
uniform vec4 uCellA[${MEMBRANE_LIMITS.cells}];
uniform vec4 uCellB[${MEMBRANE_LIMITS.cells}];
uniform int uStrandCount;
uniform vec4 uStrandA[${MEMBRANE_LIMITS.strands}];
uniform vec4 uStrandB[${MEMBRANE_LIMITS.strands}];
uniform vec3 uTone[4];
uniform vec3 uDeep[4];
uniform vec3 uPaper; uniform vec3 uInk; uniform float uDim; uniform float uGlow;
uniform float uBlend;
uniform float uWobble;
uniform float uContour;

vec3 toneAt(int t) { if (t <= 0) return uTone[0]; if (t == 1) return uTone[1]; if (t == 2) return uTone[2]; return uTone[3]; }
vec3 deepAt(int t) { if (t <= 0) return uDeep[0]; if (t == 1) return uDeep[1]; if (t == 2) return uDeep[2]; return uDeep[3]; }
vec3 toneMix(float t) { t = clamp(t, 0.0, 3.0); int a = int(floor(t)); return mix(toneAt(a), toneAt(a + 1), fract(t)); }
vec3 deepMix(float t) { t = clamp(t, 0.0, 3.0); int a = int(floor(t)); return mix(deepAt(a), deepAt(a + 1), fract(t)); }

float sdCell(vec2 p, vec4 a, vec4 b) {
  vec2 q = p - a.xy;
  float c = cos(b.w), s = sin(b.w);
  q = vec2(c * q.x + s * q.y, -s * q.x + c * q.y);
  float r = min(b.x, min(a.z, a.w));
  vec2 e = max(a.zw - vec2(r), 0.0);
  vec2 d = abs(q) - e;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
}
float sdStrand(vec2 p, vec4 a, vec4 b) {
  vec2 pa = p - a.xy, ba = a.zw - a.xy;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
  return length(pa - ba * h) - b.x * (1.0 - b.w * h);
}
float smin(float a, float b, float k) {
  float h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uSize.y * uDpr - gl_FragCoord.y) / uDpr;
  float k = max(uBlend, 1.0);
  float d = 1e5, wsum = 0.0;
  vec3 tone = vec3(0.0), deep = vec3(0.0);
  for (int i = 0; i < ${MEMBRANE_LIMITS.cells}; i++) {
    if (i >= uCellCount) break;
    vec4 a = uCellA[i], b = uCellB[i];
    if (a.z <= 0.05 || a.w <= 0.05) continue;
    float di = sdCell(p, a, b);
    d = smin(d, di, k);
    float w = exp(-clamp(di, -80.0, 200.0) / (k * 1.5)) * b.z;
    tone += w * toneMix(b.y); deep += w * deepMix(b.y); wsum += w;
  }
  for (int i = 0; i < ${MEMBRANE_LIMITS.strands}; i++) {
    if (i >= uStrandCount) break;
    vec4 a = uStrandA[i], b = uStrandB[i];
    if (b.x <= 0.05) continue;
    float di = sdStrand(p, a, b);
    d = smin(d, di, k);
    float w = exp(-clamp(di, -80.0, 200.0) / (k * 1.5)) * b.z;
    tone += w * toneMix(b.y); deep += w * deepMix(b.y); wsum += w;
  }
  tone /= max(wsum, 1e-5); deep /= max(wsum, 1e-5);
  d += (sin(p.x * 0.021 + uTime * 0.9) * sin(p.y * 0.027 - uTime * 0.7) * 0.6 + sin((p.x - p.y) * 0.017 + uTime * 1.3) * 0.4) * uWobble;
  float cover = 1.0 - smoothstep(-0.9, 0.9, d);
  float halo = exp(-max(d, 0.0) / 34.0) * (1.0 - cover) * uGlow;
  if (cover <= 0.003 && halo <= 0.004) discard;
  float depth = clamp(-d / 56.0, 0.0, 1.0);
  vec3 body = mix(mix(tone, uPaper, 0.12), deep, depth * 0.26);
  float rim = 1.0 - smoothstep(0.0, 1.9, abs(d + 1.1));
  body = mix(body, deep, rim * 0.6);
  float ring = abs(fract(-d / 14.0) - 0.5);
  float lines = (1.0 - smoothstep(0.06, 0.16, ring)) * smoothstep(0.0, -7.0, d) * exp(d / 90.0) * uContour;
  body = mix(body, deep, lines * 0.34);
  body = mix(body, uInk, uDim);
  vec3 light = mix(tone, vec3(1.0), 0.25);
  gl_FragColor = vec4(body * cover + light * halo, cover + halo);
}
`;

const uniformNames = [
  'uSize',
  'uDpr',
  'uTime',
  'uCellCount',
  'uCellA',
  'uCellB',
  'uStrandCount',
  'uStrandA',
  'uStrandB',
  'uTone',
  'uDeep',
  'uPaper',
  'uInk',
  'uDim',
  'uGlow',
  'uBlend',
  'uWobble',
  'uContour',
];

/** Parses any CSS colour the browser understands into unit RGB. */
function colorParser() {
  const probe = typeof document === 'undefined' ? null : document.createElement('canvas');
  if (probe) {
    probe.width = 1;
    probe.height = 1;
  }
  const context = probe?.getContext('2d', { willReadFrequently: true }) ?? null;
  return (value, fallback) => {
    if (!context) return fallback;
    context.clearRect(0, 0, 1, 1);
    context.fillStyle = '#000';
    context.fillStyle = value;
    context.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = context.getImageData(0, 0, 1, 1).data;
    return a === 0 ? fallback : [r / 255, g / 255, b / 255];
  };
}

export const defaultPalette = {
  tones: ['#F5B8DB', '#9AAB63', '#B6CAEB', '#F5D867'],
  deep: ['#E09CC1', '#808F53', '#8BA2C8', '#E8C84D'],
  paper: '#FBF4E6',
};

export function createMembraneRenderer(canvas) {
  const parse = colorParser();
  let width = 1;
  let height = 1;
  let dpr = 1;
  let tones = [];
  let deep = [];
  let paper = [1, 1, 1];
  let ink = [0.1, 0.09, 0.13];
  let dim = 0;
  let glow = 0;
  let cssTones = [];
  let cssDeep = [];

  const cellA = new Float32Array(MEMBRANE_LIMITS.cells * 4);
  const cellB = new Float32Array(MEMBRANE_LIMITS.cells * 4);
  const strandA = new Float32Array(MEMBRANE_LIMITS.strands * 4);
  const strandB = new Float32Array(MEMBRANE_LIMITS.strands * 4);
  const toneFlat = new Float32Array(12);
  const deepFlat = new Float32Array(12);

  let program = null;
  let fallback = null;
  let disposed = false;

  function applyPalette(palette) {
    tones = palette.tones.map((c, i) => parse(c, parse(defaultPalette.tones[i], [1, 1, 1])));
    deep = palette.deep.map((c, i) => parse(c, parse(defaultPalette.deep[i], [0.5, 0.5, 0.5])));
    paper = parse(palette.paper, parse(defaultPalette.paper, [1, 1, 1]));
    ink = parse(palette.ink ?? '#1a1620', [0.1, 0.09, 0.13]);
    dim = Math.min(1, Math.max(0, palette.dim ?? 0));
    glow = Math.min(1, Math.max(0, palette.glow ?? 0));
    cssTones = [...palette.tones];
    cssDeep = [...palette.deep];
    for (let i = 0; i < 4; i++) {
      toneFlat.set(tones[i], i * 3);
      deepFlat.set(deep[i], i * 3);
    }
  }
  applyPalette(defaultPalette);

  function compile(gl, type, source, shaders) {
    const shader = gl.createShader(type);
    if (!shader) throw new Error('Shader allocation failed');
    shaders.push(shader);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) ?? 'Shader compilation failed');
    }
    return shader;
  }

  function setupWebGL() {
    let gl = null;
    try {
      gl = canvas.getContext('webgl', {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: 'low-power',
      });
    } catch {
      gl = null;
    }
    if (!gl) return null;
    const shaders = [];
    try {
      const glProgram = gl.createProgram();
      if (!glProgram) throw new Error('Program allocation failed');
      gl.attachShader(glProgram, compile(gl, gl.VERTEX_SHADER, vertexSource, shaders));
      gl.attachShader(glProgram, compile(gl, gl.FRAGMENT_SHADER, fragmentSource, shaders));
      gl.linkProgram(glProgram);
      if (!gl.getProgramParameter(glProgram, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(glProgram) ?? 'Program link failed');
      }
      const buffer = gl.createBuffer();
      if (!buffer) throw new Error('Buffer allocation failed');
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.useProgram(glProgram);
      const position = gl.getAttribLocation(glProgram, 'aPosition');
      gl.enableVertexAttribArray(position);
      gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
      const locations = {};
      for (const name of uniformNames) locations[name] = gl.getUniformLocation(glProgram, name);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.clearColor(0, 0, 0, 0);
      return { gl, program: glProgram, buffer, shaders, locations };
    } catch (error) {
      console.warn('Membrane field: WebGL unavailable, painting a flat fallback.', error);
      for (const shader of shaders) gl.deleteShader(shader);
      return null;
    }
  }

  program = setupWebGL();
  if (!program) fallback = canvas.getContext('2d');

  function drawFallback(scene) {
    const ctx = fallback;
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.lineCap = 'round';
    for (const strand of scene.strands) {
      if (strand.r <= 0.05) continue;
      ctx.strokeStyle = cssTones[Math.round(Math.min(3, Math.max(0, strand.tone)))];
      ctx.lineWidth = strand.r * 2 * (1 - (strand.taper ?? 0) * 0.5);
      ctx.beginPath();
      ctx.moveTo(strand.ax, strand.ay);
      ctx.lineTo(strand.bx, strand.by);
      ctx.stroke();
    }
    for (const cell of scene.cells) {
      if (cell.hw <= 0.05 || cell.hh <= 0.05) continue;
      const tone = Math.round(Math.min(3, Math.max(0, cell.tone)));
      ctx.save();
      ctx.translate(cell.x, cell.y);
      ctx.rotate(cell.rot ?? 0);
      ctx.fillStyle = cssTones[tone];
      ctx.strokeStyle = cssDeep[tone];
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(-cell.hw, -cell.hh, cell.hw * 2, cell.hh * 2, Math.min(cell.r, cell.hw, cell.hh));
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawWebGL(scene) {
    const { gl, locations } = program;
    if (gl.isContextLost()) return;
    const cells = scene.cells.slice(0, MEMBRANE_LIMITS.cells);
    const strands = scene.strands.slice(0, MEMBRANE_LIMITS.strands);
    cellA.fill(0);
    cellB.fill(0);
    strandA.fill(0);
    strandB.fill(0);
    cells.forEach((c, i) => {
      cellA.set([c.x, c.y, c.hw, c.hh], i * 4);
      cellB.set([c.r, c.tone, c.w ?? 1, c.rot ?? 0], i * 4);
    });
    strands.forEach((s, i) => {
      strandA.set([s.ax, s.ay, s.bx, s.by], i * 4);
      strandB.set([s.r, s.tone, s.w ?? 1, s.taper ?? 0], i * 4);
    });
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(locations.uSize, width, height);
    gl.uniform1f(locations.uDpr, dpr);
    gl.uniform1f(locations.uTime, scene.time ?? 0);
    gl.uniform1i(locations.uCellCount, cells.length);
    gl.uniform4fv(locations.uCellA, cellA);
    gl.uniform4fv(locations.uCellB, cellB);
    gl.uniform1i(locations.uStrandCount, strands.length);
    gl.uniform4fv(locations.uStrandA, strandA);
    gl.uniform4fv(locations.uStrandB, strandB);
    gl.uniform3fv(locations.uTone, toneFlat);
    gl.uniform3fv(locations.uDeep, deepFlat);
    gl.uniform3f(locations.uInk, ink[0], ink[1], ink[2]);
    gl.uniform1f(locations.uDim, dim);
    gl.uniform1f(locations.uGlow, glow);
    gl.uniform3f(locations.uPaper, paper[0], paper[1], paper[2]);
    gl.uniform1f(locations.uBlend, scene.blend ?? 26);
    gl.uniform1f(locations.uWobble, scene.wobble ?? 0);
    gl.uniform1f(locations.uContour, scene.contour ?? 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  return {
    get status() {
      return program ? 'webgl' : 'fallback';
    },
    resize(nextWidth, nextHeight, nextDpr) {
      width = Math.max(1, nextWidth);
      height = Math.max(1, nextHeight);
      const ratio = Math.min(Math.max(nextDpr, 1), 2, Math.sqrt(1_400_000 / (width * height)));
      dpr = Math.max(0.5, ratio);
      canvas.width = Math.max(1, Math.round(width * dpr));
      canvas.height = Math.max(1, Math.round(height * dpr));
    },
    setPalette(palette) {
      applyPalette(palette);
    },
    draw(scene) {
      if (disposed) return;
      if (program) drawWebGL(scene);
      else drawFallback(scene);
    },
    dispose() {
      disposed = true;
      if (program) {
        const { gl, buffer, program: glProgram, shaders } = program;
        if (!gl.isContextLost()) {
          gl.deleteBuffer(buffer);
          gl.deleteProgram(glProgram);
          for (const shader of shaders) gl.deleteShader(shader);
        }
        program = null;
      }
      fallback = null;
    },
  };
}
