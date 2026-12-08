'use client';

import React, {
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentPropsWithoutRef,
  type CSSProperties,
  type ElementType,
  type ReactElement,
  type ReactNode,
  type Ref
} from 'react';
import { Mesh, Plane, Program, Renderer, RenderTarget, Texture, Transform, type OGLRenderingContext } from 'ogl';

export type FluidTextSmudgeProps<T extends ElementType = 'span'> = {
  children?: ReactNode;
  text?: string;
  as?: T;
  ref?: Ref<HTMLElement>;
  className?: string;
  style?: CSSProperties;
  scoped?: boolean;
  disabled?: boolean;
  kerning?: Record<string, number>;
  smudgeStrength?: number;
  chromaticAberration?: number;
  leadColor?: string;
  trailColor?: string;
  densityDissipation?: number;
  velocityDissipation?: number;
  pressureDissipation?: number;
  curl?: number;
  splatRadius?: number;
  minSpeed?: number;
  maxSpeed?: number;
  pressureIterations?: number;
  simResolution?: number;
  dyeResolution?: number;
  maxDpr?: number;
  trailLifetime?: number;
  trailPadding?: number;
  releaseDuration?: number;
  idleFadeStart?: number;
  idleFadeEnd?: number;
  idleResetDelay?: number;
  enableOnTouch?: boolean;
  zIndex?: number;
} & Omit<
  ComponentPropsWithoutRef<T>,
  | 'as'
  | 'children'
  | 'text'
  | 'ref'
  | 'className'
  | 'style'
  | 'scoped'
  | 'disabled'
  | 'kerning'
  | 'smudgeStrength'
  | 'chromaticAberration'
  | 'leadColor'
  | 'trailColor'
  | 'densityDissipation'
  | 'velocityDissipation'
  | 'pressureDissipation'
  | 'curl'
  | 'splatRadius'
  | 'minSpeed'
  | 'maxSpeed'
  | 'pressureIterations'
  | 'simResolution'
  | 'dyeResolution'
  | 'maxDpr'
  | 'trailLifetime'
  | 'trailPadding'
  | 'releaseDuration'
  | 'idleFadeStart'
  | 'idleFadeEnd'
  | 'idleResetDelay'
  | 'enableOnTouch'
  | 'zIndex'
>;

interface SmudgeOptions {
  smudgeStrength: number;
  chromaticAberration: number;
  leadColor: string;
  trailColor: string;
  densityDissipation: number;
  velocityDissipation: number;
  pressureDissipation: number;
  curl: number;
  splatRadius: number;
  minSpeed: number;
  maxSpeed: number;
  pressureIterations: number;
  simResolution: number;
  dyeResolution: number;
  maxDpr: number;
  trailLifetime: number;
  trailPadding: number;
  releaseDuration: number;
  idleFadeStart: number;
  idleFadeEnd: number;
  idleResetDelay: number;
  enableOnTouch: boolean;
  zIndex: number;
}

interface NormalizedEntryOpts extends SmudgeOptions {
  leadRgb: [number, number, number];
  trailRgb: [number, number, number];
}

interface FloatSpec {
  internalFormat: number;
  type: number;
  linear: boolean;
}

interface PingPong {
  read: RenderTarget;
  write: RenderTarget;
  swap: () => void;
}

interface Pass {
  mesh: Mesh;
  u: Record<string, { value: unknown }>;
}

interface SmudgePasses {
  scale: Pass;
  splat: Pass;
  advect: Pass;
  divergence: Pass;
  curl: Pass;
  vorticity: Pass;
  pressure: Pass;
  gradient: Pass;
}

interface RasterBox {
  l: number;
  t: number;
  w: number;
  h: number;
  R0l: number;
  R0t: number;
  clipped: boolean;
}

interface SmudgeEntry {
  el: HTMLElement;
  opts: NormalizedEntryOpts;
  chars: HTMLElement[];
  cv: HTMLCanvasElement;
  tex: Texture;
  program: Program;
  mesh: Mesh;
  on: boolean;
  rel: boolean;
  relAt: number;
  dirty: boolean;
  sig: string;
  box: RasterBox | null;
}

interface SplatItem {
  x: number;
  y: number;
  dx: number;
  dy: number;
  t: number;
  splatRadius: number;
}

interface TrailPoint {
  x: number;
  y: number;
  t: number;
}

const BASE_VS = `precision highp float;
attribute vec3 position;attribute vec2 uv;uniform vec2 texelSize;
varying vec2 vUv;varying vec2 vL;varying vec2 vR;varying vec2 vT;varying vec2 vB;
void main(){vUv=uv;vL=vUv-vec2(texelSize.x,0.);vR=vUv+vec2(texelSize.x,0.);
vT=vUv+vec2(0.,texelSize.y);vB=vUv-vec2(0.,texelSize.y);gl_Position=vec4(position.xy,0.,1.);}`;

const SCALE_FS = `precision highp float;varying vec2 vUv;uniform sampler2D uTexture;uniform float value;
void main(){gl_FragColor=value*texture2D(uTexture,vUv);}`;

const SPLAT_FS = `precision highp float;varying vec2 vUv;uniform sampler2D uTarget;
uniform float aspectRatio;uniform vec3 color;uniform vec2 point;uniform float radius;
void main(){vec2 p=vUv-point;p.x*=aspectRatio;
gl_FragColor=vec4(texture2D(uTarget,vUv).xyz+exp(-dot(p,p)/radius)*color,1.);}`;

const ADVECT_FS = `precision highp float;varying vec2 vUv;uniform sampler2D uVelocity;
uniform sampler2D uSource;uniform vec2 texelSize;uniform float dt;uniform float dissipation;
void main(){vec2 coord=vUv-dt*texture2D(uVelocity,vUv).xy*texelSize;
gl_FragColor=dissipation*texture2D(uSource,coord);gl_FragColor.a=1.;}`;

const DIVERGENCE_FS = `precision highp float;varying vec2 vUv;varying vec2 vL;varying vec2 vR;
varying vec2 vT;varying vec2 vB;uniform sampler2D uVelocity;
void main(){float L=texture2D(uVelocity,vL).x;float R=texture2D(uVelocity,vR).x;
float T=texture2D(uVelocity,vT).y;float B=texture2D(uVelocity,vB).y;vec2 C=texture2D(uVelocity,vUv).xy;
if(vL.x<0.)L=-C.x;if(vR.x>1.)R=-C.x;if(vT.y>1.)T=-C.y;if(vB.y<0.)B=-C.y;
gl_FragColor=vec4(.5*(R-L+T-B),0.,0.,1.);}`;

const CURL_FS = `precision highp float;varying vec2 vUv;varying vec2 vL;varying vec2 vR;
varying vec2 vT;varying vec2 vB;uniform sampler2D uVelocity;
void main(){float L=texture2D(uVelocity,vL).y;float R=texture2D(uVelocity,vR).y;
float T=texture2D(uVelocity,vT).x;float B=texture2D(uVelocity,vB).x;
gl_FragColor=vec4(.5*(R-L-T+B),0.,0.,1.);}`;

const VORTICITY_FS = `precision highp float;varying vec2 vUv;varying vec2 vL;varying vec2 vR;
varying vec2 vT;varying vec2 vB;uniform sampler2D uVelocity;uniform sampler2D uCurl;
uniform float curl;uniform float dt;
void main(){float L=texture2D(uCurl,vL).x;float R=texture2D(uCurl,vR).x;
float T=texture2D(uCurl,vT).x;float B=texture2D(uCurl,vB).x;float C=texture2D(uCurl,vUv).x;
vec2 f=.5*vec2(abs(T)-abs(B),abs(R)-abs(L));f/=length(f)+.0001;f*=curl*C;f.y*=-1.;
gl_FragColor=vec4(texture2D(uVelocity,vUv).xy+f*dt,0.,1.);}`;

const PRESSURE_FS = `precision highp float;varying vec2 vUv;varying vec2 vL;varying vec2 vR;
varying vec2 vT;varying vec2 vB;uniform sampler2D uPressure;uniform sampler2D uDivergence;
void main(){float L=texture2D(uPressure,vL).x;float R=texture2D(uPressure,vR).x;
float T=texture2D(uPressure,vT).x;float B=texture2D(uPressure,vB).x;
gl_FragColor=vec4((L+R+B+T-texture2D(uDivergence,vUv).x)*.25,0.,0.,1.);}`;

const GRADIENT_FS = `precision highp float;varying vec2 vUv;varying vec2 vL;varying vec2 vR;
varying vec2 vT;varying vec2 vB;uniform sampler2D uPressure;uniform sampler2D uVelocity;
void main(){float L=texture2D(uPressure,vL).x;float R=texture2D(uPressure,vR).x;
float T=texture2D(uPressure,vT).x;float B=texture2D(uPressure,vB).x;
gl_FragColor=vec4(texture2D(uVelocity,vUv).xy-vec2(R-L,T-B),0.,1.);}`;

const COMPOSITE_FS = `precision highp float;varying vec2 vUv;uniform sampler2D tUi;
uniform sampler2D tFluid;uniform float uK;uniform float uCA;uniform vec2 texelSize;
uniform vec3 uLeadColor;uniform vec3 uTrailColor;
void main(){vec2 st=texture2D(tFluid,vUv).rg*uK;
float wk=smoothstep(.35,1.2,20.*length(st/max(texelSize,vec2(1e-6))));
if(wk<=0.){gl_FragColor=texture2D(tUi,vUv);return;}
vec2 uv=vUv;vec4 c=vec4(0.);
for(int i=0;i<20;i++){uv-=st;c+=texture2D(tUi,uv);}c/=20.;
float lead=max(texture2D(tUi,vUv-st*23.).a-c.a,0.)*uCA;
float trail=max(texture2D(tUi,vUv+st*3.).a-c.a,0.)*uCA;
c.rgb+=uLeadColor*lead+uTrailColor*trail;c.a=min(1.,c.a+lead+trail);
gl_FragColor=mix(texture2D(tUi,vUv),c,wk);}`;

const UI_VS = `precision highp float;attribute vec3 position;attribute vec2 uv;
uniform vec4 uRect;uniform vec2 uViewport;varying vec2 vUv;
void main(){vUv=uv;vec2 px=uRect.xy+vec2(uv.x,1.-uv.y)*uRect.zw;
vec2 ndc=(px/max(uViewport,vec2(1.)))*2.-1.;gl_Position=vec4(ndc.x,-ndc.y,0.,1.);}`;

const UI_FS = `precision highp float;uniform sampler2D uMap;uniform float uAlpha;varying vec2 vUv;
void main(){gl_FragColor=texture2D(uMap,vUv)*uAlpha;}`;

const clamp = (v: number, min = 0, max = 1): number => Math.min(max, Math.max(min, v));
const smoothstep = (e0: number, e1: number, x: number): number => {
  if (e1 <= e0) return x >= e1 ? 1 : 0;
  const t = clamp((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};

let colorParseCtx: CanvasRenderingContext2D | null = null;

function parseColor(color: string, out: [number, number, number]): void {
  const c = String(color || '').trim();
  const s = /^#([0-9a-f]{3})$/i.exec(c);
  if (s) {
    for (let i = 0; i < 3; i++) out[i] = parseInt(s[1][i] + s[1][i], 16) / 255;
    return;
  }
  const f = /^#([0-9a-f]{6})(?:[0-9a-f]{2})?$/i.exec(c);
  if (f) {
    for (let i = 0; i < 3; i++) out[i] = parseInt(f[1].slice(i * 2, i * 2 + 2), 16) / 255;
    return;
  }
  const rgb = /^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i.exec(c);
  if (rgb) {
    out[0] = clamp(Number(rgb[1]) / 255);
    out[1] = clamp(Number(rgb[2]) / 255);
    out[2] = clamp(Number(rgb[3]) / 255);
    return;
  }
  if (typeof document !== 'undefined') {
    if (!colorParseCtx) {
      const cv = document.createElement('canvas');
      cv.width = 1;
      cv.height = 1;
      colorParseCtx = cv.getContext('2d', { willReadFrequently: true });
    }
    if (colorParseCtx) {
      colorParseCtx.clearRect(0, 0, 1, 1);
      colorParseCtx.fillStyle = '#000000';
      colorParseCtx.fillStyle = c;
      colorParseCtx.fillRect(0, 0, 1, 1);
      const px = colorParseCtx.getImageData(0, 0, 1, 1).data;
      out[0] = px[0] / 255;
      out[1] = px[1] / 255;
      out[2] = px[2] / 255;
    }
  }
}

function isTransparentCssColor(val: string): boolean {
  const s = String(val || '')
    .trim()
    .toLowerCase();
  if (!s || s === 'transparent') return true;
  const rgba = /^rgba\([^,]+,[^,]+,[^,]+,\s*([\d.]+)\s*\)$/.exec(s);
  if (rgba) return parseFloat(rgba[1]) <= 0.005;
  const modern = /^rgba?\([^/]+\/\s*([\d.]+)(%?)\s*\)$/.exec(s);
  if (modern) return parseFloat(modern[1]) <= 0.005;
  return false;
}

function buildLinearGradientFill(
  ctx: CanvasRenderingContext2D,
  bgImage: string,
  rx: number,
  ry: number,
  rw: number,
  rh: number
): CanvasGradient | null {
  const match = /linear-gradient\(([\s\S]+)\)/i.exec(bgImage || '');
  if (!match || rw <= 0 || rh <= 0) return null;

  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  const inner = match[1];
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (ch === '(') depth++;
    else if (ch === ')') depth--;
    else if (ch === ',' && depth === 0) {
      parts.push(inner.slice(start, i).trim());
      start = i + 1;
    }
  }
  parts.push(inner.slice(start).trim());
  if (parts.length < 2) return null;

  let angleDeg = 180;
  let stopIdx = 0;
  const first = parts[0].toLowerCase();
  const degMatch = /^(-?[\d.]+)deg$/.exec(first);
  if (degMatch) {
    angleDeg = parseFloat(degMatch[1]);
    stopIdx = 1;
  } else if (first.startsWith('to ')) {
    const dirs = first.slice(3).trim();
    const map: Record<string, number> = {
      top: 0,
      'top right': 45,
      'right top': 45,
      right: 90,
      'bottom right': 135,
      'right bottom': 135,
      bottom: 180,
      'bottom left': 225,
      'left bottom': 225,
      left: 270,
      'top left': 315,
      'left top': 315
    };
    if (dirs in map) {
      angleDeg = map[dirs];
      stopIdx = 1;
    }
  }

  const rawStops = parts.slice(stopIdx);
  if (rawStops.length < 2) return null;

  const rad = ((angleDeg - 90) * Math.PI) / 180;
  const dx = Math.cos(rad);
  const dy = Math.sin(rad);
  const halfLen = (Math.abs(dx * rw) + Math.abs(dy * rh)) * 0.5;
  const cx = rx + rw * 0.5;
  const cy = ry + rh * 0.5;
  const grad = ctx.createLinearGradient(cx - dx * halfLen, cy - dy * halfLen, cx + dx * halfLen, cy + dy * halfLen);

  try {
    for (let idx = 0; idx < rawStops.length; idx++) {
      const token = rawStops[idx];
      const stopMatch = /^(.*?)(?:\s+([\d.]+)%|\s+([\d.]+)px)?$/.exec(token);
      const col = stopMatch ? stopMatch[1].trim() : token;
      if (!col) return null;
      let offset = idx / (rawStops.length - 1);
      if (stopMatch?.[2]) offset = clamp(parseFloat(stopMatch[2]) / 100);
      grad.addColorStop(offset, col);
    }
  } catch {
    return null;
  }
  return grad;
}

function probeFloatFormat(renderer: Renderer): FloatSpec | null {
  const gl = renderer.gl;
  const test = (internalFormat: number, type: number, filter: number): boolean => {
    const tex = gl.createTexture();
    const fbo = gl.createFramebuffer();
    if (!tex || !fbo) return false;
    renderer.activeTexture(0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    renderer.state.textureUnits[0] = -1;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, 4, 4, 0, gl.RGBA, type, null);
    renderer.bindFramebuffer({ buffer: fbo });
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    renderer.bindFramebuffer();
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    return ok;
  };

  if (renderer.isWebgl2) {
    const gl2 = gl as WebGL2RenderingContext;
    renderer.getExtension('EXT_color_buffer_float');
    renderer.getExtension('EXT_color_buffer_half_float');
    if (test(gl2.RGBA16F, gl2.HALF_FLOAT, gl2.LINEAR)) {
      return { internalFormat: gl2.RGBA16F, type: gl2.HALF_FLOAT, linear: true };
    }
    if (test(gl2.RGBA16F, gl2.HALF_FLOAT, gl2.NEAREST)) {
      return { internalFormat: gl2.RGBA16F, type: gl2.HALF_FLOAT, linear: false };
    }
    if (renderer.getExtension('OES_texture_float_linear') && test(gl2.RGBA32F, gl2.FLOAT, gl2.LINEAR)) {
      return { internalFormat: gl2.RGBA32F, type: gl2.FLOAT, linear: true };
    }
  } else {
    const half = renderer.getExtension('OES_texture_half_float') as OES_texture_half_float | null;
    const halfLin = renderer.getExtension('OES_texture_half_float_linear');
    const flt = renderer.getExtension('OES_texture_float');
    const fltLin = renderer.getExtension('OES_texture_float_linear');
    renderer.getExtension('EXT_color_buffer_half_float');
    if (half && halfLin && test(gl.RGBA, half.HALF_FLOAT_OES, gl.LINEAR)) {
      return { internalFormat: gl.RGBA, type: half.HALF_FLOAT_OES, linear: true };
    }
    if (half && test(gl.RGBA, half.HALF_FLOAT_OES, gl.NEAREST)) {
      return { internalFormat: gl.RGBA, type: half.HALF_FLOAT_OES, linear: false };
    }
    if (flt && fltLin && test(gl.RGBA, gl.FLOAT, gl.LINEAR)) {
      return { internalFormat: gl.RGBA, type: gl.FLOAT, linear: true };
    }
  }
  return null;
}

function disposeRT(gl: OGLRenderingContext, rt: RenderTarget): void {
  gl.deleteFramebuffer(rt.buffer);
  rt.textures.forEach(t => gl.deleteTexture(t.texture));
}

function getVisibleRect(el: HTMLElement, rect: DOMRect): { l: number; t: number; r: number; b: number } | null {
  let l = rect.left;
  let t = rect.top;
  let r = rect.right;
  let b = rect.bottom;
  if (r <= l || b <= t) return null;

  let cur: HTMLElement | null = el;
  for (let i = 0; i < 24 && cur && cur !== document.documentElement; i++) {
    const cs = getComputedStyle(cur);
    if (cs.visibility === 'hidden' || cs.display === 'none') return null;
    if (cur !== el) {
      const ovX = cs.overflowX;
      const ovY = cs.overflowY;
      if (
        ovX === 'hidden' ||
        ovX === 'clip' ||
        ovX === 'scroll' ||
        ovX === 'auto' ||
        ovY === 'hidden' ||
        ovY === 'clip' ||
        ovY === 'scroll' ||
        ovY === 'auto'
      ) {
        const cr = cur.getBoundingClientRect();
        if (ovX === 'hidden' || ovX === 'clip' || ovX === 'scroll' || ovX === 'auto') {
          l = Math.max(l, cr.left);
          r = Math.min(r, cr.right);
        }
        if (ovY === 'hidden' || ovY === 'clip' || ovY === 'scroll' || ovY === 'auto') {
          t = Math.max(t, cr.top);
          b = Math.min(b, cr.bottom);
        }
        if (r <= l || b <= t) return null;
      }
    }
    if (cs.position === 'fixed') break;
    cur = cur.parentElement;
  }
  return { l, t, r, b };
}

function rasterizeEntry(
  entry: SmudgeEntry,
  dpr: number,
  vw: number,
  vh: number,
  originX: number,
  originY: number,
  maxTex: number
): boolean {
  const el = entry.el;
  const rect = el.getBoundingClientRect();
  const rootCs = getComputedStyle(el);
  const fontSize = parseFloat(rootCs.fontSize) || 24;
  const pad = Math.max(24, fontSize * 0.5);

  const left = Math.max(rect.left - pad, originX - vw * 0.5);
  const top = Math.max(rect.top - pad, originY - vh * 0.5);
  const right = Math.min(rect.right + pad, originX + vw * 1.5);
  const bottom = Math.min(rect.bottom + pad, originY + vh * 1.5);
  if (right <= left || bottom <= top) return false;

  const alignedL = Math.floor(left * dpr) / dpr;
  const alignedT = Math.floor(top * dpr) / dpr;
  const pxW = Math.min(maxTex, Math.ceil((right - alignedL) * dpr));
  const pxH = Math.min(maxTex, Math.ceil((bottom - alignedT) * dpr));
  if (pxW <= 0 || pxH <= 0) return false;

  const cv = entry.cv;
  if (cv.width !== pxW || cv.height !== pxH) {
    cv.width = pxW;
    cv.height = pxH;
  }

  const ctx = cv.getContext('2d');
  if (!ctx) return false;

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, pxW, pxH);
  ctx.scale(dpr, dpr);
  ctx.textBaseline = 'alphabetic';

  const styleCache = new Map<Element, CSSStyleDeclaration>();
  const alphaCache = new Map<Element, number>();
  const getStyle = (node: Element): CSSStyleDeclaration => {
    let cs = styleCache.get(node);
    if (!cs) {
      cs = getComputedStyle(node);
      styleCache.set(node, cs);
    }
    return cs;
  };
  const getOpacity = (node: Element): number => {
    if (node === el) return 1;
    let a = alphaCache.get(node);
    if (a !== undefined) return a;
    const parent = node.parentElement;
    const raw = parseFloat(getStyle(node).opacity);
    a = (Number.isFinite(raw) ? raw : 1) * (parent ? getOpacity(parent) : 1);
    alphaCache.set(node, a);
    return a;
  };
  const hasAnyTransform = (node: Element): boolean => {
    let cur: Element | null = node;
    for (let i = 0; i < 8 && cur && cur !== document.body; i++) {
      if (getStyle(cur).transform !== 'none') return true;
      if (cur === el) break;
      cur = cur.parentElement;
    }
    return false;
  };

  let lastFont = '';
  let drawnAny = false;
  for (const ch of entry.chars) {
    const cr = ch.getBoundingClientRect();
    if (
      cr.height <= 0 ||
      cr.right < alignedL ||
      cr.left > alignedL + pxW / dpr ||
      cr.bottom < alignedT ||
      cr.top > alignedT + pxH / dpr
    ) {
      continue;
    }

    const parent = ch.parentElement || el;
    const cs = getStyle(parent);
    const parentAlpha = getOpacity(parent);
    if (parentAlpha < 0.01) continue;

    const fontStr = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    if (fontStr !== lastFont) {
      ctx.font = fontStr;
      lastFont = fontStr;
    }

    let text = ch.textContent || '';
    if (cs.textTransform === 'uppercase') text = text.toUpperCase();
    else if (cs.textTransform === 'lowercase') text = text.toLowerCase();
    else if (cs.textTransform === 'capitalize' && ch.dataset.smudgeCap === '1') {
      text = text.toUpperCase();
    }

    const rawFill = cs.webkitTextFillColor || cs.color;
    const strokeW = parseFloat(cs.webkitTextStrokeWidth || '0');
    let fillStyle: string | CanvasGradient = rawFill;

    if (isTransparentCssColor(rawFill)) {
      let clipTarget: HTMLElement | null = null;
      if (cs.webkitBackgroundClip === 'text' || cs.backgroundClip === 'text') {
        clipTarget = parent;
      } else if (rootCs.webkitBackgroundClip === 'text' || rootCs.backgroundClip === 'text') {
        clipTarget = el;
      }
      if (clipTarget) {
        const bgCs = getStyle(clipTarget);
        const clipRect = clipTarget.getBoundingClientRect();
        const grad = buildLinearGradientFill(
          ctx,
          bgCs.backgroundImage,
          clipRect.left - cr.left,
          clipRect.top - cr.top,
          clipRect.width,
          clipRect.height
        );
        if (grad) {
          fillStyle = grad;
        } else if (strokeW <= 0) {
          return false;
        }
      } else if (strokeW <= 0 && isTransparentCssColor(cs.color)) {
        return false;
      } else if (strokeW <= 0) {
        fillStyle = cs.color;
      }
    }

    const m = ctx.measureText(text);
    const fs = parseFloat(cs.fontSize) || fontSize;
    const asc = m.fontBoundingBoxAscent || fs * 0.8;
    const desc = m.fontBoundingBoxDescent || fs * 0.2;
    const transformed = hasAnyTransform(parent);
    const scaleX = transformed && ch.offsetWidth ? cr.width / ch.offsetWidth : 1;
    const wordBox = ch.closest<HTMLElement>('[data-smudge-word]');
    const wordRect = transformed && wordBox ? wordBox.getBoundingClientRect() : null;
    const scaleY =
      transformed && wordBox && wordBox.offsetHeight && wordRect ? wordRect.height / wordBox.offsetHeight : scaleX;
    const contentH = (transformed && scaleY ? cr.height / scaleY : cr.height) || fs;

    ctx.globalAlpha = parentAlpha;
    ctx.fillStyle = fillStyle;
    ctx.save();
    ctx.translate(cr.left - alignedL, cr.top - alignedT);
    if (scaleX !== 1 || scaleY !== 1) ctx.scale(scaleX, scaleY);

    const baseY = (contentH - (asc + desc)) / 2 + asc;
    ctx.fillText(text, 0, baseY);
    if (strokeW > 0) {
      ctx.lineWidth = strokeW;
      ctx.strokeStyle = cs.webkitTextStrokeColor || cs.color;
      ctx.strokeText(text, 0, baseY);
    }
    ctx.restore();
    drawnAny = true;
  }

  ctx.globalAlpha = 1;
  if (!drawnAny) return false;
  entry.box = {
    l: alignedL,
    t: alignedT,
    w: pxW / dpr,
    h: pxH / dpr,
    R0l: rect.left,
    R0t: rect.top,
    clipped:
      left > rect.left - pad + 0.5 ||
      top > rect.top - pad + 0.5 ||
      right < rect.right + pad - 0.5 ||
      bottom < rect.bottom + pad - 0.5
  };
  entry.tex.image = cv;
  entry.tex.needsUpdate = true;
  return true;
}

function readEffectiveOpacity(el: HTMLElement): number {
  let a = 1;
  let cur: HTMLElement | null = el;
  for (let i = 0; i < 12 && cur && cur !== document.body; i++) {
    const raw = parseFloat(getComputedStyle(cur).opacity);
    a *= Number.isFinite(raw) ? raw : 1;
    cur = cur.parentElement;
  }
  return a;
}

function normalizeEntryOpts(raw: SmudgeOptions): NormalizedEntryOpts {
  const leadRgb: [number, number, number] = [1, 0.18, 0.39];
  const trailRgb: [number, number, number] = [0, 0.84, 1];
  parseColor(raw.leadColor, leadRgb);
  parseColor(raw.trailColor, trailRgb);
  return { ...raw, leadRgb, trailRgb };
}

class SmudgeRuntime {
  opts: NormalizedEntryOpts;
  activeOpts: NormalizedEntryOpts;
  container: HTMLElement | null;
  canvas: HTMLCanvasElement;
  renderer: Renderer | null = null;
  quadGeom: Plane | null = null;
  uiScene: Transform | null = null;
  uiTarget: RenderTarget | null = null;
  compositeMesh: Mesh | null = null;
  compositeProgram: Program | null = null;
  dummyTex: Texture | null = null;
  fluidPrograms: Program[] = [];
  passes!: SmudgePasses;
  dye: PingPong | null = null;
  vel!: PingPong;
  pres!: PingPong;
  div!: RenderTarget;
  curlRT!: RenderTarget;
  floatSpec: FloatSpec | null = null;
  simRes: number;
  dyeRes: number;
  maxDpr: number;
  entries = new Map<HTMLElement, SmudgeEntry>();
  queue: SplatItem[] = [];
  trail: TrailPoint[] = [];
  pointer = { x: 0, y: 0, init: false };
  viewportU: [number, number] = [1, 1];
  texelU: [number, number] = [1, 1];
  leadRgb: [number, number, number];
  trailRgb: [number, number, number];
  simTexelU: [number, number];
  lastMove = 0;
  lastTick = 0;
  acc = 0;
  rafId = 0;
  running = false;
  rendered = false;
  fluidDirty = false;
  contextLost = false;
  disposed = false;
  vw = 0;
  vh = 0;
  ox = 0;
  oy = 0;
  dpr = 1;
  maxTex = 4096;
  resizeObs: ResizeObserver | null = null;

  constructor(opts: SmudgeOptions, container: HTMLElement | null) {
    this.opts = normalizeEntryOpts(opts);
    this.activeOpts = this.opts;
    this.container = container;
    this.leadRgb = [...this.opts.leadRgb];
    this.trailRgb = [...this.opts.trailRgb];
    this.simRes = Math.max(32, Math.round(this.opts.simResolution));
    this.dyeRes = Math.max(64, Math.round(this.opts.dyeResolution));
    this.maxDpr = this.opts.maxDpr;
    this.simTexelU = [1 / this.simRes, 1 / this.simRes];

    const canvas = document.createElement('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.cssText = container
      ? `position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:${this.opts.zIndex};display:block;`
      : `position:fixed;inset:0;width:100%;height:100%;pointer-events:none;z-index:${this.opts.zIndex};display:block;`;
    this.canvas = canvas;

    this.initGL();
    if (!this.renderer) {
      this.disposed = true;
      return;
    }

    const host = container ?? document.body;
    if (container && getComputedStyle(container).position === 'static') {
      container.style.position = 'relative';
    }
    host.appendChild(canvas);

    window.addEventListener('pointermove', this.onPointerMove, { passive: true });
    document.addEventListener('pointerleave', this.resetPointer);
    window.addEventListener('pointerup', this.onPointerUp, { passive: true });
    window.addEventListener('pointercancel', this.resetPointer, { passive: true });
    window.addEventListener('blur', this.resetPointer);
    canvas.addEventListener('webglcontextlost', this.onContextLost);
    canvas.addEventListener('webglcontextrestored', this.onContextRestored);

    document.fonts?.ready?.then(() => this.markAllDirty());
    document.fonts?.addEventListener?.('loadingdone', this.onFontsLoaded);
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObs = new ResizeObserver(() => this.markAllDirty());
    }
  }

  allocateFluidTargets(simRes: number, dyeRes: number): void {
    if (!this.renderer || !this.floatSpec) return;
    const gl = this.renderer.gl;
    if (this.dye) {
      for (const t of [this.dye, this.vel, this.pres]) {
        disposeRT(gl, t.read);
        disposeRT(gl, t.write);
      }
      disposeRT(gl, this.div);
      disposeRT(gl, this.curlRT);
    }

    const lin = this.floatSpec.linear ? gl.LINEAR : gl.NEAREST;
    const makeRT = (size: number, filter: number): RenderTarget =>
      new RenderTarget(gl, {
        width: size,
        height: size,
        depth: false,
        internalFormat: this.floatSpec!.internalFormat,
        type: this.floatSpec!.type,
        minFilter: filter,
        magFilter: filter
      });
    const pingPong = (size: number, filter: number): PingPong => {
      const pair: PingPong = {
        read: makeRT(size, filter),
        write: makeRT(size, filter),
        swap() {
          const t = pair.read;
          pair.read = pair.write;
          pair.write = t;
        }
      };
      return pair;
    };

    this.simRes = Math.max(32, Math.round(simRes));
    this.dyeRes = Math.max(64, Math.round(dyeRes));
    this.simTexelU[0] = 1 / this.simRes;
    this.simTexelU[1] = 1 / this.simRes;
    this.dye = pingPong(this.dyeRes, lin);
    this.vel = pingPong(this.simRes, lin);
    this.pres = pingPong(this.simRes, gl.NEAREST);
    this.div = makeRT(this.simRes, gl.NEAREST);
    this.curlRT = makeRT(this.simRes, gl.NEAREST);
    this.fluidDirty = false;
  }

  initGL(): void {
    let renderer: Renderer;
    try {
      renderer = new Renderer({
        canvas: this.canvas,
        antialias: false,
        alpha: true,
        depth: false,
        stencil: false,
        premultipliedAlpha: true,
        autoClear: false,
        dpr: Math.min(window.devicePixelRatio || 1, this.maxDpr)
      });
      if (!renderer.gl) return;
    } catch {
      return;
    }

    const spec = probeFloatFormat(renderer);
    if (!spec) return;

    const gl = renderer.gl;
    gl.clearColor(0, 0, 0, 0);
    this.maxTex = Math.min(8192, (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096);
    this.renderer = renderer;
    this.floatSpec = spec;
    this.dye = null;
    this.allocateFluidTargets(this.simRes, this.dyeRes);

    this.dummyTex = new Texture(gl, { generateMipmaps: false });
    this.quadGeom = new Plane(gl, { width: 2, height: 2 });
    this.uiScene = new Transform();
    this.uiTarget = new RenderTarget(gl, {
      width: 2,
      height: 2,
      depth: false,
      minFilter: gl.LINEAR,
      magFilter: gl.LINEAR
    });
    this.canvas.style.width = '100%';
    this.canvas.style.height = '100%';

    const pass = (fragment: string, uniforms: Record<string, { value: unknown }>): Pass => {
      const program = new Program(gl, {
        vertex: BASE_VS,
        fragment,
        uniforms: { texelSize: { value: this.simTexelU }, ...uniforms },
        transparent: false,
        depthTest: false,
        depthWrite: false,
        cullFace: false
      });
      this.fluidPrograms.push(program);
      return {
        mesh: new Mesh(gl, { geometry: this.quadGeom!, program, frustumCulled: false }),
        u: program.uniforms
      };
    };

    this.passes = {
      scale: pass(SCALE_FS, { uTexture: { value: this.dummyTex }, value: { value: 1 } }),
      splat: pass(SPLAT_FS, {
        uTarget: { value: this.dummyTex },
        aspectRatio: { value: 1 },
        color: { value: [0, 0, 0] },
        point: { value: [0, 0] },
        radius: { value: 1 }
      }),
      advect: pass(ADVECT_FS, {
        uVelocity: { value: this.dummyTex },
        uSource: { value: this.dummyTex },
        dt: { value: 0.016 },
        dissipation: { value: 1 }
      }),
      divergence: pass(DIVERGENCE_FS, { uVelocity: { value: this.dummyTex } }),
      curl: pass(CURL_FS, { uVelocity: { value: this.dummyTex } }),
      vorticity: pass(VORTICITY_FS, {
        uVelocity: { value: this.dummyTex },
        uCurl: { value: this.dummyTex },
        curl: { value: 0.1 },
        dt: { value: 0.016 }
      }),
      pressure: pass(PRESSURE_FS, {
        uPressure: { value: this.dummyTex },
        uDivergence: { value: this.dummyTex }
      }),
      gradient: pass(GRADIENT_FS, {
        uPressure: { value: this.dummyTex },
        uVelocity: { value: this.dummyTex }
      })
    };

    this.compositeProgram = new Program(gl, {
      vertex: BASE_VS,
      fragment: COMPOSITE_FS,
      uniforms: {
        texelSize: { value: this.texelU },
        tUi: { value: this.uiTarget.texture },
        tFluid: { value: this.dye!.read.texture },
        uK: { value: this.opts.smudgeStrength },
        uCA: { value: this.opts.chromaticAberration },
        uLeadColor: { value: this.leadRgb },
        uTrailColor: { value: this.trailRgb }
      },
      transparent: false,
      depthTest: false,
      depthWrite: false,
      cullFace: false
    });
    this.compositeMesh = new Mesh(gl, {
      geometry: this.quadGeom,
      program: this.compositeProgram,
      frustumCulled: false
    });
  }

  tearDownGL(loseCtx: boolean): void {
    const gl = this.renderer?.gl;
    this.entries.forEach(e => {
      e.mesh.setParent(null);
      gl?.deleteTexture(e.tex.texture);
      e.program.remove();
    });
    if (gl && this.uiTarget) {
      if (this.dye) {
        for (const t of [this.dye, this.vel, this.pres]) {
          disposeRT(gl, t.read);
          disposeRT(gl, t.write);
        }
        disposeRT(gl, this.div);
        disposeRT(gl, this.curlRT);
      }
      disposeRT(gl, this.uiTarget);
      if (this.dummyTex) gl.deleteTexture(this.dummyTex.texture);
    }
    this.quadGeom?.remove();
    this.fluidPrograms.forEach(p => p.remove());
    this.fluidPrograms = [];
    this.compositeProgram?.remove();
    if (loseCtx) gl?.getExtension('WEBGL_lose_context')?.loseContext();
    this.renderer = null;
    this.dye = null;
    this.uiTarget = null;
  }

  syncRuntimeConfig(entryOpts: NormalizedEntryOpts): void {
    const nextSim = Math.max(32, Math.round(entryOpts.simResolution));
    const nextDye = Math.max(64, Math.round(entryOpts.dyeResolution));
    if (this.renderer && (nextSim !== this.simRes || nextDye !== this.dyeRes)) {
      this.allocateFluidTargets(nextSim, nextDye);
    } else {
      this.simRes = nextSim;
      this.dyeRes = nextDye;
    }
    if (entryOpts.maxDpr !== this.maxDpr) {
      this.maxDpr = entryOpts.maxDpr;
      this.dpr = 0;
    }
    let maxZ = entryOpts.zIndex;
    this.entries.forEach(e => {
      if (e.opts.zIndex > maxZ) maxZ = e.opts.zIndex;
    });
    this.canvas.style.zIndex = String(maxZ);
  }

  updateEntry(el: HTMLElement, nextOpts: SmudgeOptions): void {
    const normalized = normalizeEntryOpts(nextOpts);
    const entry = this.entries.get(el);
    if (entry) entry.opts = normalized;
    this.opts = normalized;
    this.activeOpts = normalized;
    this.syncRuntimeConfig(normalized);
  }

  register(el: HTMLElement, entryOpts: SmudgeOptions): void {
    if (this.disposed || !this.renderer || !this.uiScene || !this.quadGeom) return;
    const normalized = normalizeEntryOpts(entryOpts);
    const chars = Array.from(el.querySelectorAll<HTMLElement>('[data-smudge-char]'));
    const prev = this.entries.get(el);
    if (prev) {
      prev.chars = chars;
      prev.dirty = true;
      prev.opts = normalized;
      this.syncRuntimeConfig(normalized);
      return;
    }

    const gl = this.renderer.gl;
    const cv = document.createElement('canvas');
    const tex = new Texture(gl, {
      image: cv,
      generateMipmaps: false,
      minFilter: gl.LINEAR,
      magFilter: gl.LINEAR,
      flipY: true,
      premultiplyAlpha: true
    });
    const program = new Program(gl, {
      vertex: UI_VS,
      fragment: UI_FS,
      uniforms: {
        uRect: { value: [0, 0, 1, 1] },
        uViewport: { value: this.viewportU },
        uMap: { value: tex },
        uAlpha: { value: 1 }
      },
      transparent: true,
      depthTest: false,
      depthWrite: false,
      cullFace: false
    });
    const mesh = new Mesh(gl, { geometry: this.quadGeom, program, frustumCulled: false });
    mesh.visible = false;
    mesh.setParent(this.uiScene);

    this.entries.set(el, {
      el,
      opts: normalized,
      chars,
      cv,
      tex,
      program,
      mesh,
      on: false,
      rel: false,
      relAt: 0,
      dirty: true,
      sig: '',
      box: null
    });
    this.activeOpts = normalized;
    this.syncRuntimeConfig(normalized);
    this.resizeObs?.observe(el);
  }

  unregister(el: HTMLElement): void {
    const entry = this.entries.get(el);
    if (!entry) return;
    this.resizeObs?.unobserve(el);
    entry.mesh.setParent(null);
    this.renderer?.gl.deleteTexture(entry.tex.texture);
    entry.program.remove();
    delete entry.el.dataset.smudgeGl;
    this.entries.delete(el);
  }

  markDirty(el: HTMLElement): void {
    const entry = this.entries.get(el);
    if (!entry) return;
    entry.chars = Array.from(el.querySelectorAll<HTMLElement>('[data-smudge-char]'));
    entry.dirty = true;
  }

  markAllDirty(): void {
    this.entries.forEach(e => {
      e.dirty = true;
    });
  }

  onFontsLoaded = (): void => this.markAllDirty();

  onContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    cancelAnimationFrame(this.rafId);
    this.running = false;
    this.rendered = false;
    this.fluidDirty = false;
    this.entries.forEach(entry => {
      entry.on = false;
      entry.rel = false;
      entry.mesh.visible = false;
      delete entry.el.dataset.smudgeGl;
    });
    this.renderer = null;
  };

  onContextRestored = (): void => {
    this.contextLost = false;
    this.vw = 0;
    this.vh = 0;
    this.dpr = 0;
    const saved = Array.from(this.entries.values()).map(entry => ({
      el: entry.el,
      opts: entry.opts
    }));
    this.entries.clear();
    this.initGL();
    if (!this.renderer) return;
    saved.forEach(({ el, opts }) => this.register(el, opts));
    if (this.trail.length > 0) {
      this.lastTick = performance.now();
      this.tick(this.lastTick);
    }
  };

  resetPointer = (): void => {
    this.pointer.init = false;
  };

  onPointerUp = (e: PointerEvent): void => {
    if (e.pointerType !== 'mouse') this.pointer.init = false;
  };

  pickEntryOptsForPoint(clientX: number, clientY: number): NormalizedEntryOpts {
    let best: NormalizedEntryOpts | null = null;
    let bestDist = Infinity;
    this.entries.forEach(entry => {
      const r = entry.el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      const dx = Math.max(r.left - clientX, 0, clientX - r.right);
      const dy = Math.max(r.top - clientY, 0, clientY - r.bottom);
      const dist = dx * dx + dy * dy;
      if (dist < bestDist) {
        bestDist = dist;
        best = entry.opts;
      }
    });
    return best ?? this.activeOpts;
  }

  onPointerMove = (e: PointerEvent): void => {
    if (this.disposed || this.contextLost || !this.renderer || this.entries.size === 0) return;
    const opts = this.pickEntryOptsForPoint(e.clientX, e.clientY);
    if (e.pointerType === 'touch' && !opts.enableOnTouch) {
      let anyTouch = false;
      this.entries.forEach(entry => {
        if (entry.opts.enableOnTouch) anyTouch = true;
      });
      if (!anyTouch) return;
    }

    const events = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : null;
    const list = events && events.length > 1 ? events : [e];
    const now = performance.now();
    const scale = list.length;

    const bounds = this.container?.getBoundingClientRect();
    const ox = bounds ? bounds.left : 0;
    const oy = bounds ? bounds.top : 0;
    const w = Math.max(1, bounds ? bounds.width : window.innerWidth);
    const h = Math.max(1, bounds ? bounds.height : window.innerHeight);

    for (const ev of list) {
      const x = ev.clientX;
      const y = ev.clientY;
      if (!this.pointer.init) {
        this.pointer.init = true;
        this.pointer.x = x;
        this.pointer.y = y;
      }
      let dx = x - this.pointer.x;
      let dy = y - this.pointer.y;
      if (dx) dx /= Math.max(1, Math.abs(dx) / 20);
      if (dy) dy /= Math.max(1, Math.abs(dy) / 20);
      this.pointer.x = x;
      this.pointer.y = y;

      if (dx || dy) {
        const lx = x - ox;
        const ly = y - oy;
        const spd = Math.hypot(dx * 5 * scale, -dy * 5 * scale);
        const t = clamp((spd - opts.minSpeed) / Math.max(1e-4, opts.maxSpeed - opts.minSpeed)) * 2;
        if (t > 1e-4) {
          this.queue.push({ x: lx / w, y: 1 - ly / h, dx: dx * 5, dy: -dy * 5, t, splatRadius: opts.splatRadius });
        }
        this.trail.push({ x, y, t: now });
      }
    }

    if (this.queue.length > 400) this.queue.splice(0, this.queue.length - 400);
    this.activeOpts = opts;
    this.lastMove = now;
    if (!this.running) {
      this.running = true;
      this.lastTick = now;
      this.acc = 0;
      this.rafId = requestAnimationFrame(this.loop);
    }
  };

  loop = (now: number): void => {
    if (!this.running || this.disposed || this.contextLost) return;
    this.rafId = requestAnimationFrame(this.loop);
    this.tick(now);
  };

  blit(pass: Pass, target: RenderTarget): void {
    this.renderer?.render({ scene: pass.mesh, target, clear: false, update: false, sort: false });
  }

  stepFluid(opts: NormalizedEntryOpts): void {
    if (!this.dye) return;
    const p = this.passes;
    const aspect = this.vw / Math.max(1, this.vh);
    while (this.queue.length > 0) {
      const s = this.queue.shift()!;
      p.splat.u.aspectRatio.value = aspect;
      (p.splat.u.point.value as [number, number])[0] = s.x;
      (p.splat.u.point.value as [number, number])[1] = s.y;
      (p.splat.u.color.value as [number, number, number])[0] = s.dx;
      (p.splat.u.color.value as [number, number, number])[1] = s.dy;
      (p.splat.u.color.value as [number, number, number])[2] = 1;
      p.splat.u.radius.value = ((s.splatRadius ?? opts.splatRadius) / 100) * s.t;
      p.splat.u.uTarget.value = this.vel.read.texture;
      this.blit(p.splat, this.vel.write);
      this.vel.swap();
      p.splat.u.uTarget.value = this.dye.read.texture;
      this.blit(p.splat, this.dye.write);
      this.dye.swap();
    }

    p.curl.u.uVelocity.value = this.vel.read.texture;
    this.blit(p.curl, this.curlRT);

    p.vorticity.u.uVelocity.value = this.vel.read.texture;
    p.vorticity.u.uCurl.value = this.curlRT.texture;
    p.vorticity.u.curl.value = opts.curl;
    this.blit(p.vorticity, this.vel.write);
    this.vel.swap();

    p.divergence.u.uVelocity.value = this.vel.read.texture;
    this.blit(p.divergence, this.div);

    p.scale.u.uTexture.value = this.pres.read.texture;
    p.scale.u.value.value = opts.pressureDissipation;
    this.blit(p.scale, this.pres.write);
    this.pres.swap();

    p.pressure.u.uDivergence.value = this.div.texture;
    const iters = Math.max(1, Math.round(opts.pressureIterations));
    for (let i = 0; i < iters; i++) {
      p.pressure.u.uPressure.value = this.pres.read.texture;
      this.blit(p.pressure, this.pres.write);
      this.pres.swap();
    }

    p.gradient.u.uPressure.value = this.pres.read.texture;
    p.gradient.u.uVelocity.value = this.vel.read.texture;
    this.blit(p.gradient, this.vel.write);
    this.vel.swap();

    p.advect.u.uVelocity.value = this.vel.read.texture;
    p.advect.u.uSource.value = this.vel.read.texture;
    p.advect.u.dissipation.value = opts.velocityDissipation;
    this.blit(p.advect, this.vel.write);
    this.vel.swap();

    p.advect.u.uVelocity.value = this.vel.read.texture;
    p.advect.u.uSource.value = this.dye.read.texture;
    p.advect.u.dissipation.value = opts.densityDissipation;
    this.blit(p.advect, this.dye.write);
    this.dye.swap();
  }

  resetFluid(): void {
    if (!this.dye) return;
    this.queue.length = 0;
    this.passes.scale.u.value.value = 0;
    for (const rt of [this.dye, this.vel, this.pres]) {
      this.passes.scale.u.uTexture.value = rt.read.texture;
      this.blit(this.passes.scale, rt.write);
      rt.swap();
    }
  }

  tick(now: number): void {
    if (
      !this.renderer ||
      !this.uiScene ||
      !this.uiTarget ||
      !this.compositeProgram ||
      !this.compositeMesh ||
      !this.dye
    ) {
      return;
    }

    const dt = Math.min(0.1, (now - this.lastTick) / 1000) || 0.016;
    this.lastTick = now;

    const bounds = this.container?.getBoundingClientRect();
    const ox = bounds ? bounds.left : 0;
    const oy = bounds ? bounds.top : 0;
    const vw = Math.round(bounds ? bounds.width : window.innerWidth);
    const vh = Math.round(bounds ? bounds.height : window.innerHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxDpr);

    if (vw !== this.vw || vh !== this.vh || dpr !== this.dpr || ox !== this.ox || oy !== this.oy) {
      const resized = vw !== this.vw || vh !== this.vh || dpr !== this.dpr;
      this.vw = vw;
      this.vh = vh;
      this.ox = ox;
      this.oy = oy;
      this.dpr = dpr;
      if (resized) {
        this.renderer.dpr = dpr;
        this.renderer.setSize(Math.max(1, vw), Math.max(1, vh));
        this.canvas.style.width = '100%';
        this.canvas.style.height = '100%';
        this.uiTarget.setSize(this.renderer.gl.canvas.width, this.renderer.gl.canvas.height);
        this.viewportU[0] = Math.max(1, vw);
        this.viewportU[1] = Math.max(1, vh);
        this.texelU[0] = 1 / Math.max(1, vw);
        this.texelU[1] = 1 / Math.max(1, vh);
        this.markAllDirty();
      }
    }

    let maxLifetime = 0;
    this.entries.forEach(e => {
      if (e.opts.trailLifetime > maxLifetime) maxLifetime = e.opts.trailLifetime;
    });
    while (this.trail.length > 0 && now - this.trail[0].t > (maxLifetime || this.activeOpts.trailLifetime)) {
      this.trail.shift();
    }

    let minX = 1e9;
    let minY = 1e9;
    let maxX = -1e9;
    let maxY = -1e9;
    for (const pt of this.trail) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }

    const host = this.container ?? document.body;
    if (this.canvas.parentElement !== host) host.appendChild(this.canvas);

    const domUpdates: Array<{ el: HTMLElement; glOn: boolean }> = [];
    let anyActive = false;
    let primaryEntry: SmudgeEntry | null = null;
    let primaryDist = Infinity;

    for (const entry of this.entries.values()) {
      const el = entry.el;
      const eOpts = entry.opts;
      const pad = eOpts.trailPadding;
      const rect = el.getBoundingClientRect();
      const hasRecentTrail = this.trail.some(pt => now - pt.t <= eOpts.trailLifetime);

      const inBox =
        hasRecentTrail &&
        rect.width > 0 &&
        rect.bottom > oy - 40 &&
        rect.top < oy + vh + 40 &&
        rect.right > ox - 40 &&
        rect.left < ox + vw + 40 &&
        rect.right > minX - pad &&
        rect.left < maxX + pad &&
        rect.bottom > minY - pad &&
        rect.top < maxY + pad;

      let visible = false;
      if (inBox) {
        const visRect = getVisibleRect(el, rect);
        if (visRect) {
          const vl = Math.max(1, visRect.l);
          const vr = Math.min(window.innerWidth - 1, visRect.r);
          const vt = Math.max(1, visRect.t);
          const vb = Math.min(window.innerHeight - 1, visRect.b);
          if (vr > vl && vb > vt) {
            outer: for (const fy of [0.5, 0.25, 0.75]) {
              const y = clamp(vt + (vb - vt) * fy, 1, window.innerHeight - 1);
              for (const fx of [0.5, 0.2, 0.8]) {
                const x = clamp(vl + (vr - vl) * fx, 1, window.innerWidth - 1);
                const hit = document.elementFromPoint(x, y);
                if (hit && (el.contains(hit) || hit.contains(el))) {
                  visible = true;
                  break outer;
                }
              }
            }
          }
        }
      }

      if (!visible) {
        if (entry.on) {
          entry.on = false;
          entry.rel = true;
          entry.relAt = now;
          domUpdates.push({ el, glOn: false });
        }
        if (entry.rel) {
          const fade = 1 - smoothstep(0, eOpts.releaseDuration, now - entry.relAt);
          if (fade <= 0 || !entry.box) {
            entry.rel = false;
            entry.mesh.visible = false;
          } else {
            entry.program.uniforms.uAlpha.value = fade * readEffectiveOpacity(el);
            const box = entry.box;
            const uRect = entry.program.uniforms.uRect.value as [number, number, number, number];
            uRect[0] = Math.round((box.l + rect.left - box.R0l - ox) * dpr) / dpr;
            uRect[1] = Math.round((box.t + rect.top - box.R0t - oy) * dpr) / dpr;
            uRect[2] = box.w;
            uRect[3] = box.h;
            anyActive = true;
            if (!primaryEntry) primaryEntry = entry;
          }
        }
        continue;
      }

      const first = entry.chars[0]?.getBoundingClientRect() ?? rect;
      const last = entry.chars[entry.chars.length - 1]?.getBoundingClientRect() ?? rect;
      const sig = [
        rect.width,
        rect.height,
        first.left - rect.left,
        first.top - rect.top,
        last.left - rect.left,
        last.top - rect.top,
        first.width
      ]
        .map(n => Math.round(n * 2))
        .join(',');

      const movedClipped = Boolean(
        entry.box?.clipped && (Math.abs(rect.left - entry.box.R0l) > 40 || Math.abs(rect.top - entry.box.R0t) > 40)
      );

      if (!entry.on || entry.dirty || sig !== entry.sig || movedClipped) {
        if (!entry.on) {
          entry.chars = Array.from(el.querySelectorAll<HTMLElement>('[data-smudge-char]'));
        }
        if (!rasterizeEntry(entry, dpr, vw, vh, ox, oy, this.maxTex)) {
          if (entry.on || entry.rel) {
            entry.on = false;
            entry.rel = false;
            entry.mesh.visible = false;
            domUpdates.push({ el, glOn: false });
          }
          continue;
        }
        entry.sig = sig;
        entry.dirty = false;
      }

      if (!entry.on) {
        entry.on = true;
        entry.rel = false;
        entry.mesh.visible = true;
        domUpdates.push({ el, glOn: true });
      }

      entry.program.uniforms.uAlpha.value = readEffectiveOpacity(el);
      const box = entry.box!;
      const uRect = entry.program.uniforms.uRect.value as [number, number, number, number];
      uRect[0] = Math.round((box.l + rect.left - box.R0l - ox) * dpr) / dpr;
      uRect[1] = Math.round((box.t + rect.top - box.R0t - oy) * dpr) / dpr;
      uRect[2] = box.w;
      uRect[3] = box.h;
      anyActive = true;

      if (this.pointer.init) {
        const dx = Math.max(rect.left - this.pointer.x, 0, this.pointer.x - rect.right);
        const dy = Math.max(rect.top - this.pointer.y, 0, this.pointer.y - rect.bottom);
        const d = dx * dx + dy * dy;
        if (d < primaryDist) {
          primaryDist = d;
          primaryEntry = entry;
        }
      } else if (!primaryEntry) {
        primaryEntry = entry;
      }
    }

    for (const u of domUpdates) {
      if (u.glOn) u.el.dataset.smudgeGl = 'true';
      else delete u.el.dataset.smudgeGl;
    }

    const activeOpts = primaryEntry ? primaryEntry.opts : this.activeOpts;

    if (anyActive) {
      this.leadRgb[0] = activeOpts.leadRgb[0];
      this.leadRgb[1] = activeOpts.leadRgb[1];
      this.leadRgb[2] = activeOpts.leadRgb[2];
      this.trailRgb[0] = activeOpts.trailRgb[0];
      this.trailRgb[1] = activeOpts.trailRgb[1];
      this.trailRgb[2] = activeOpts.trailRgb[2];

      this.acc += dt;
      let steps = 0;
      while (this.acc >= 1 / 60 && steps < 3) {
        this.stepFluid(activeOpts);
        this.acc -= 1 / 60;
        steps++;
      }
      if (this.acc > 0.1) this.acc = 0;
      this.fluidDirty = true;

      this.renderer.render({
        scene: this.uiScene,
        target: this.uiTarget,
        clear: true,
        update: false,
        sort: false
      });

      const idle = 1 - smoothstep(activeOpts.idleFadeStart, activeOpts.idleFadeEnd, (now - this.lastMove) / 1000);
      this.compositeProgram.uniforms.tFluid.value = this.dye.read.texture;
      this.compositeProgram.uniforms.uK.value = activeOpts.smudgeStrength * idle;
      this.compositeProgram.uniforms.uCA.value = activeOpts.chromaticAberration * idle;

      this.renderer.render({
        scene: this.compositeMesh,
        clear: true,
        update: false,
        sort: false
      });
      this.rendered = true;
    } else {
      if (this.fluidDirty) this.resetFluid();
      this.fluidDirty = false;
      this.queue.length = 0;
      this.acc = 0;
      if (this.rendered) {
        this.renderer.bindFramebuffer();
        this.renderer.setViewport(this.renderer.gl.canvas.width, this.renderer.gl.canvas.height);
        this.renderer.gl.clear(this.renderer.gl.COLOR_BUFFER_BIT);
        this.rendered = false;
      }
      if (now - this.lastMove > activeOpts.idleResetDelay) {
        this.resetFluid();
        this.trail.length = 0;
        this.running = false;
        cancelAnimationFrame(this.rafId);
      }
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.running = false;
    this.resizeObs?.disconnect();
    window.removeEventListener('pointermove', this.onPointerMove);
    document.removeEventListener('pointerleave', this.resetPointer);
    window.removeEventListener('pointerup', this.onPointerUp);
    window.removeEventListener('pointercancel', this.resetPointer);
    window.removeEventListener('blur', this.resetPointer);
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
    document.fonts?.removeEventListener?.('loadingdone', this.onFontsLoaded);

    this.entries.forEach(e => delete e.el.dataset.smudgeGl);
    this.tearDownGL(true);
    this.entries.clear();
    this.canvas.remove();
  }
}

let sharedRuntime: SmudgeRuntime | null = null;
let sharedCount = 0;

function useSmudgeSupported(enableOnTouch: boolean): boolean {
  const [supported, setSupported] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const reduceMq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const fineMq = window.matchMedia('(hover: hover) and (pointer: fine)');
    const sync = (): void => setSupported(!reduceMq.matches && (enableOnTouch || fineMq.matches));
    sync();
    reduceMq.addEventListener?.('change', sync);
    fineMq.addEventListener?.('change', sync);
    return () => {
      reduceMq.removeEventListener?.('change', sync);
      fineMq.removeEventListener?.('change', sync);
    };
  }, [enableOnTouch]);

  return supported;
}

const segmenter =
  typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function'
    ? new Intl.Segmenter(undefined, { granularity: 'grapheme' })
    : null;

const splitGraphemes = (str: string): string[] =>
  segmenter ? Array.from(segmenter.segment(str), s => s.segment) : Array.from(str);

const WORD_CLASS =
  'inline-block whitespace-nowrap transition-[filter] ease-[cubic-bezier(0.4,0,0.2,1)] group-data-[smudge-gl=true]/smudge:duration-0! group-data-[smudge-gl=true]/smudge:[filter:opacity(0)]';

const SKIP_SPLIT_TAGS = new Set([
  'area',
  'audio',
  'base',
  'br',
  'canvas',
  'col',
  'embed',
  'hr',
  'iframe',
  'img',
  'input',
  'link',
  'math',
  'meta',
  'noscript',
  'param',
  'script',
  'source',
  'style',
  'svg',
  'textarea',
  'track',
  'video',
  'wbr'
]);

const INTERACTIVE_TAGS = new Set(['a', 'button', 'details', 'input', 'label', 'select', 'summary', 'textarea']);

function hasInteractiveDescendant(node: ReactNode): boolean {
  if (Array.isArray(node)) return node.some(hasInteractiveDescendant);
  if (React.isValidElement(node)) {
    const el = node as ReactElement<{
      children?: ReactNode;
      tabIndex?: number;
      onClick?: unknown;
      href?: unknown;
    }>;
    if (typeof el.type === 'string' && INTERACTIVE_TAGS.has(el.type)) return true;
    const p = el.props || {};
    if (p.tabIndex !== undefined || p.onClick !== undefined || p.href !== undefined) return true;
    return hasInteractiveDescendant(p.children);
  }
  return false;
}

function splitTextLine(
  text: string,
  keyPrefix: string,
  kerning: Record<string, number> | undefined,
  releaseMs: number,
  capState: { needCap: boolean }
): ReactNode[] {
  const out: ReactNode[] = [];
  text.split(/(\s+)/).forEach((token, ti) => {
    if (!token) return;
    if (/^\s+$/.test(token)) {
      capState.needCap = true;
      out.push(token);
      return;
    }
    const glyphs = splitGraphemes(token);
    out.push(
      <span
        key={`${keyPrefix}-w-${ti}`}
        data-smudge-word=""
        className={WORD_CLASS}
        style={{ transitionDuration: `${releaseMs}ms` }}
      >
        {glyphs.map((ch, ci) => {
          const isWordChar = /[\p{L}\p{N}]/u.test(ch);
          const isCap = capState.needCap && isWordChar;
          if (isWordChar) capState.needCap = false;
          else if (/[-–—/]/.test(ch)) capState.needCap = true;

          const next = glyphs[ci + 1];
          const margin = next ? (kerning?.[(ch + next).toUpperCase()] ?? 0) : 0;
          return (
            <span
              key={`${keyPrefix}-c-${ti}-${ci}`}
              data-smudge-char=""
              data-smudge-cap={isCap ? '1' : undefined}
              className="inline"
              style={margin ? { marginRight: `${margin}em` } : undefined}
            >
              {ch}
            </span>
          );
        })}
      </span>
    );
  });
  return out;
}

function splitTextNodes(
  text: string,
  keyPrefix: string,
  kerning: Record<string, number> | undefined,
  releaseMs: number,
  capState: { needCap: boolean }
): ReactNode[] {
  const lines = text.split(/\r?\n|\\n/);
  if (lines.length === 1) {
    return splitTextLine(lines[0], keyPrefix, kerning, releaseMs, capState);
  }
  const out: ReactNode[] = [];
  lines.forEach((line, li) => {
    if (li > 0) {
      capState.needCap = true;
      out.push(<br key={`${keyPrefix}-br-${li}`} />);
    }
    if (line) out.push(...splitTextLine(line, `${keyPrefix}-l-${li}`, kerning, releaseMs, capState));
  });
  return out;
}

function splitChildrenTree(
  node: ReactNode,
  keyPrefix: string,
  kerning: Record<string, number> | undefined,
  releaseMs: number,
  capState: { needCap: boolean }
): ReactNode {
  if (node === null || node === undefined || typeof node === 'boolean') return node;
  if (typeof node === 'string' || typeof node === 'number') {
    return splitTextNodes(String(node), keyPrefix, kerning, releaseMs, capState);
  }
  if (Array.isArray(node)) {
    return node.map((c, i) => (
      <Fragment key={`${keyPrefix}-${i}`}>
        {splitChildrenTree(c, `${keyPrefix}-${i}`, kerning, releaseMs, capState)}
      </Fragment>
    ));
  }
  if (React.isValidElement(node)) {
    const el = node as ReactElement<{ children?: ReactNode }>;
    if (el.type === Fragment) {
      return (
        <Fragment key={el.key ?? keyPrefix}>
          {splitChildrenTree(el.props.children, `${keyPrefix}-f`, kerning, releaseMs, capState)}
        </Fragment>
      );
    }
    if (el.type === 'br') {
      capState.needCap = true;
      return el;
    }
    if (typeof el.type !== 'string' || SKIP_SPLIT_TAGS.has(el.type) || el.props.children === undefined) {
      return el;
    }
    return React.cloneElement(
      el,
      undefined,
      splitChildrenTree(el.props.children, `${keyPrefix}-e`, kerning, releaseMs, capState)
    );
  }
  return node;
}

function renderPlainContent(node: ReactNode, keyPrefix: string): ReactNode {
  if (typeof node === 'string' || typeof node === 'number') {
    const lines = String(node).split(/\r?\n|\\n/);
    if (lines.length === 1) return lines[0];
    return lines.map((line, i) => (
      <Fragment key={`${keyPrefix}-pl-${i}`}>
        {i > 0 && <br />}
        {line}
      </Fragment>
    ));
  }
  if (Array.isArray(node)) {
    return node.map((c, i) => (
      <Fragment key={`${keyPrefix}-pa-${i}`}>{renderPlainContent(c, `${keyPrefix}-pa-${i}`)}</Fragment>
    ));
  }
  if (React.isValidElement(node)) {
    const el = node as ReactElement<{ children?: ReactNode }>;
    if (typeof el.type !== 'string' || SKIP_SPLIT_TAGS.has(el.type) || el.props.children === undefined) {
      return el;
    }
    return React.cloneElement(el, undefined, renderPlainContent(el.props.children, `${keyPrefix}-pe`));
  }
  return node;
}

function extractPlainText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node).replace(/\r?\n|\\n/g, ' ');
  if (Array.isArray(node)) return node.map(extractPlainText).join('').replace(/\s+/g, ' ').trim();
  if (React.isValidElement(node)) {
    if (node.type === 'br') return ' ';
    return extractPlainText((node as ReactElement<{ children?: ReactNode }>).props.children);
  }
  return '';
}

function FluidTextSmudge<T extends ElementType = 'span'>({
  children,
  text = '',
  as = 'span' as T,
  className = '',
  style,
  scoped = false,
  disabled = false,
  kerning,
  smudgeStrength = 3.78e-6,
  chromaticAberration = 0.13,
  leadColor = '#ff2e63',
  trailColor = '#00d6ff',
  densityDissipation = 0.95,
  velocityDissipation = 0.8891,
  pressureDissipation = 0.925,
  curl = 0.1,
  splatRadius = 0.7,
  minSpeed = 5,
  maxSpeed = 78,
  pressureIterations = 3,
  simResolution = 128,
  dyeResolution = 512,
  maxDpr = 2,
  trailLifetime = 2200,
  trailPadding = 200,
  releaseDuration = 550,
  idleFadeStart = 1.1,
  idleFadeEnd = 2.1,
  idleResetDelay = 2400,
  enableOnTouch = false,
  zIndex = 20,
  ...rest
}: FluidTextSmudgeProps<T>) {
  const tag: ElementType = as ?? 'span';
  const { ref: forwardedRef, ...domRest } = rest as Record<string, unknown> & { ref?: Ref<HTMLElement> };
  const hostRef = useRef<HTMLElement | null>(null);
  const runtimeRef = useRef<SmudgeRuntime | null>(null);

  const setHostRef = useCallback(
    (node: HTMLElement | null) => {
      hostRef.current = node;
      if (typeof forwardedRef === 'function') forwardedRef(node);
      else if (forwardedRef && typeof forwardedRef === 'object') {
        (forwardedRef as React.MutableRefObject<HTMLElement | null>).current = node;
      }
    },
    [forwardedRef]
  );

  const supported = useSmudgeSupported(enableOnTouch);
  const active = !disabled && supported;
  const content = children ?? text;

  const options = useMemo<SmudgeOptions>(
    () => ({
      smudgeStrength,
      chromaticAberration,
      leadColor,
      trailColor,
      densityDissipation,
      velocityDissipation,
      pressureDissipation,
      curl,
      splatRadius,
      minSpeed,
      maxSpeed,
      pressureIterations,
      simResolution,
      dyeResolution,
      maxDpr,
      trailLifetime,
      trailPadding,
      releaseDuration,
      idleFadeStart,
      idleFadeEnd,
      idleResetDelay,
      enableOnTouch,
      zIndex
    }),
    [
      smudgeStrength,
      chromaticAberration,
      leadColor,
      trailColor,
      densityDissipation,
      velocityDissipation,
      pressureDissipation,
      curl,
      splatRadius,
      minSpeed,
      maxSpeed,
      pressureIterations,
      simResolution,
      dyeResolution,
      maxDpr,
      trailLifetime,
      trailPadding,
      releaseDuration,
      idleFadeStart,
      idleFadeEnd,
      idleResetDelay,
      enableOnTouch,
      zIndex
    ]
  );

  const latestOptsRef = useRef(options);

  useEffect(() => {
    latestOptsRef.current = options;
  }, [options]);

  const isInteractive = useMemo(() => hasInteractiveDescendant(content), [content]);

  const renderedContent = useMemo(
    () =>
      active
        ? splitChildrenTree(content, 's', kerning, releaseDuration, { needCap: true })
        : renderPlainContent(content, 'p'),
    [active, content, kerning, releaseDuration]
  );

  const plainLabel = useMemo(() => extractPlainText(content), [content]);

  useEffect(() => {
    const el = hostRef.current;
    if (!active || !el) return;

    let rt: SmudgeRuntime;
    if (scoped) {
      rt = new SmudgeRuntime(latestOptsRef.current, el);
    } else {
      if (sharedCount++ === 0 || !sharedRuntime) {
        sharedRuntime = new SmudgeRuntime(latestOptsRef.current, null);
      }
      rt = sharedRuntime;
    }

    runtimeRef.current = rt;
    rt.register(el, latestOptsRef.current);

    return () => {
      rt.unregister(el);
      runtimeRef.current = null;
      if (scoped) {
        rt.dispose();
      } else if (--sharedCount <= 0) {
        sharedCount = 0;
        sharedRuntime?.dispose();
        sharedRuntime = null;
      }
    };
  }, [active, scoped]);

  useEffect(() => {
    const el = hostRef.current;
    if (active && el && runtimeRef.current) {
      runtimeRef.current.updateEntry(el, options);
    }
  }, [active, options]);

  useEffect(() => {
    if (active && hostRef.current) {
      runtimeRef.current?.markDirty(hostRef.current);
    }
  }, [active, renderedContent, className, style]);

  return React.createElement(
    tag,
    {
      ...domRest,
      ref: setHostRef,
      className: ['group/smudge', scoped && 'relative', 'inline-block', className].filter(Boolean).join(' '),
      style
    },
    active && plainLabel && !isInteractive ? (
      <>
        <span className="sr-only">{plainLabel}</span>
        <span aria-hidden="true">{renderedContent}</span>
      </>
    ) : (
      renderedContent
    )
  );
}

export default FluidTextSmudge;
