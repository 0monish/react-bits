import code from '@content/TextAnimations/FluidTextSmudge/FluidTextSmudge.jsx?raw';
import css from '@content/TextAnimations/FluidTextSmudge/FluidTextSmudge.css?raw';
import tailwind from '@tailwind/TextAnimations/FluidTextSmudge/FluidTextSmudge.jsx?raw';
import tsCode from '@ts-default/TextAnimations/FluidTextSmudge/FluidTextSmudge.tsx?raw';
import tsTailwind from '@ts-tailwind/TextAnimations/FluidTextSmudge/FluidTextSmudge.tsx?raw';

export const fluidTextSmudge = {
  dependencies: `ogl`,
  usage: `import FluidTextSmudge from './FluidTextSmudge';

<FluidTextSmudge
  as="h1"
  text="FLUID\\nKINETICS"
  smudgeStrength={3.78e-6}
  chromaticAberration={0.13}
  leadColor="#ff2e63"
  trailColor="#00d6ff"
  style={{ fontSize: '4rem', fontWeight: 700, letterSpacing: '-0.03em' }}
/>`,
  code,
  css,
  tailwind,
  tsCode,
  tsTailwind
};
