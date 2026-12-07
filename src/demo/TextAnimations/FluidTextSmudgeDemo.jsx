import { Fragment, useMemo } from 'react';
import { Box, Text } from '@chakra-ui/react';
import { CodeTab, PreviewTab, TabsLayout } from '../../components/common/TabsLayout';

import Customize from '../../components/common/Preview/Customize';
import PreviewColorPickerCustom from '../../components/common/Preview/PreviewColorPickerCustom';
import PreviewInput from '../../components/common/Preview/PreviewInput';
import PreviewSelect from '../../components/common/Preview/PreviewSelect';
import PreviewSlider from '../../components/common/Preview/PreviewSlider';
import PreviewSwitch from '../../components/common/Preview/PreviewSwitch';
import CodeExample from '../../components/code/CodeExample';
import Dependencies from '../../components/code/Dependencies';
import PropTable from '../../components/common/Preview/PropTable';
import RefreshButton from '../../components/common/Preview/RefreshButton';
import useComponentProps from '../../hooks/useComponentProps';
import useForceRerender from '../../hooks/useForceRerender';
import { ComponentPropsProvider } from '../../components/context/ComponentPropsContext';
import { useColorModeValue } from '../../components/setup/color-mode';

import FluidTextSmudge from '../../content/TextAnimations/FluidTextSmudge/FluidTextSmudge';
import { fluidTextSmudge } from '../../constants/code/TextAnimations/fluidTextSmudgeCode';

const LOOK = {
  smudgeStrength: 3.78e-6,
  chromaticAberration: 0.13,
  leadColor: '#ff2e63',
  trailColor: '#00d6ff',
  densityDissipation: 0.95,
  velocityDissipation: 0.8891,
  pressureDissipation: 0.925,
  curl: 0.1,
  splatRadius: 0.7,
  minSpeed: 5,
  maxSpeed: 78,
  pressureIterations: 3,
  simResolution: 128,
  dyeResolution: 512,
  maxDpr: 2,
  trailLifetime: 2200,
  trailPadding: 200,
  releaseDuration: 550,
  idleFadeStart: 1.1,
  idleFadeEnd: 2.1,
  idleResetDelay: 2400,
  enableOnTouch: false,
  scoped: false
};

const PRESETS = {
  ink: { ...LOOK },
  cyber: {
    ...LOOK,
    smudgeStrength: 5.4e-6,
    chromaticAberration: 0.24,
    leadColor: '#ff007f',
    trailColor: '#00f5d4',
    curl: 0.35,
    densityDissipation: 0.965,
    velocityDissipation: 0.91
  },
  solar: {
    ...LOOK,
    smudgeStrength: 4.5e-6,
    chromaticAberration: 0.18,
    leadColor: '#ff5500',
    trailColor: '#ffd500',
    curl: 0.22,
    densityDissipation: 0.955,
    velocityDissipation: 0.9
  },
  velvet: {
    ...LOOK,
    smudgeStrength: 3.1e-6,
    chromaticAberration: 0.09,
    leadColor: '#c084fc',
    trailColor: '#38bdf8',
    curl: 0.08,
    densityDissipation: 0.97,
    velocityDissipation: 0.925
  }
};

const PRESET_OPTIONS = [
  { value: 'ink', label: 'Liquid Ink' },
  { value: 'cyber', label: 'Cyber Fringe' },
  { value: 'solar', label: 'Solar Flare' },
  { value: 'velvet', label: 'Velvet Drift' }
];

const DEFAULT_PROPS = {
  preset: 'ink',
  text: 'FLUID\\nKINETICS',
  subtitle: 'Navier-Stokes pointer smear with directional chromatic fringe across DOM typography.',
  fontSize: 92,
  textColor: '',
  ...LOOK
};

const propData = [
  {
    name: 'children',
    type: 'ReactNode',
    default: '-',
    description: 'Inline text or nested inline React elements to rasterize and smudge.'
  },
  {
    name: 'text',
    type: 'string',
    default: "''",
    description: 'Fallback plain text content used when children are not provided.'
  },
  {
    name: 'as',
    type: 'ElementType',
    default: "'span'",
    description: 'HTML tag or component rendered for the outer text wrapper.'
  },
  {
    name: 'scoped',
    type: 'boolean',
    default: 'false',
    description: 'Attach the WebGL canvas inside this element instead of sharing one fixed viewport canvas.'
  },
  {
    name: 'disabled',
    type: 'boolean',
    default: 'false',
    description: 'Bypass glyph splitting and WebGL fluid rendering.'
  },
  {
    name: 'smudgeStrength',
    type: 'number',
    default: '3.78e-6',
    description: 'Scalar multiplier converting fluid velocity vectors into directional UV smear offsets.'
  },
  {
    name: 'chromaticAberration',
    type: 'number',
    default: '0.13',
    description: 'Intensity of the leading and trailing color fringe along smeared glyph edges.'
  },
  {
    name: 'leadColor',
    type: 'string',
    default: "'#ff2e63'",
    description: 'Hex or rgb color applied to the leading chromatic fringe.'
  },
  {
    name: 'trailColor',
    type: 'string',
    default: "'#00d6ff'",
    description: 'Hex or rgb color applied to the trailing chromatic fringe.'
  },
  {
    name: 'densityDissipation',
    type: 'number',
    default: '0.95',
    description: 'Per-step decay multiplier for the advected dye/smudge field (0 to 1).'
  },
  {
    name: 'velocityDissipation',
    type: 'number',
    default: '0.8891',
    description: 'Per-step decay multiplier for fluid velocity momentum (0 to 1).'
  },
  {
    name: 'pressureDissipation',
    type: 'number',
    default: '0.925',
    description: 'Per-step pressure field retention factor before Jacobi projection.'
  },
  {
    name: 'curl',
    type: 'number',
    default: '0.1',
    description: 'Vorticity confinement strength adding micro-swirl detail to pointer wakes.'
  },
  {
    name: 'splatRadius',
    type: 'number',
    default: '0.7',
    description: 'Normalized base radius of each pointer velocity splat.'
  },
  {
    name: 'minSpeed',
    type: 'number',
    default: '5',
    description: 'Minimum pointer speed threshold before velocity splats begin injecting impulse.'
  },
  {
    name: 'maxSpeed',
    type: 'number',
    default: '78',
    description: 'Pointer speed ceiling corresponding to maximum splat radius modulation.'
  },
  {
    name: 'pressureIterations',
    type: 'number',
    default: '3',
    description: 'Number of Jacobi solver passes per simulation step.'
  },
  {
    name: 'simResolution',
    type: 'number',
    default: '128',
    description: 'Resolution of the velocity, divergence, curl, and pressure render targets.'
  },
  {
    name: 'dyeResolution',
    type: 'number',
    default: '512',
    description: 'Resolution of the advected smudge field render target.'
  },
  {
    name: 'maxDpr',
    type: 'number',
    default: '2',
    description: 'Maximum device pixel ratio used for offscreen glyph rasterization and output canvas.'
  },
  {
    name: 'trailLifetime',
    type: 'number',
    default: '2200',
    description: 'Duration in milliseconds that recent pointer points keep nearby elements awake.'
  },
  {
    name: 'trailPadding',
    type: 'number',
    default: '200',
    description: 'Pixel margin around the pointer trail bounding box used to activate nearby elements.'
  },
  {
    name: 'releaseDuration',
    type: 'number',
    default: '550',
    description: 'Cross-fade duration in milliseconds when handing an idle element back to crisp DOM text.'
  },
  {
    name: 'idleFadeStart',
    type: 'number',
    default: '1.1',
    description: 'Idle time in seconds before smear and chromatic aberration smoothly start fading out.'
  },
  {
    name: 'idleFadeEnd',
    type: 'number',
    default: '2.1',
    description: 'Idle time in seconds when smear intensity reaches zero.'
  },
  {
    name: 'idleResetDelay',
    type: 'number',
    default: '2400',
    description: 'Idle time in milliseconds before the simulation targets clear and the loop sleeps.'
  },
  {
    name: 'enableOnTouch',
    type: 'boolean',
    default: 'false',
    description: 'Allow smudge interaction on touch/coarse-pointer devices.'
  },
  {
    name: 'zIndex',
    type: 'number',
    default: '20',
    description: 'CSS z-index applied to the WebGL overlay canvas.'
  },
  {
    name: 'kerning',
    type: 'Record<string, number>',
    default: '-',
    description: 'Optional optical pair adjustments in em keyed by uppercase character pairs (e.g. { AV: -0.05 }).'
  },
  {
    name: 'className',
    type: 'string',
    default: "''",
    description: 'Additional CSS classes applied to the host element.'
  },
  {
    name: 'style',
    type: 'CSSProperties',
    default: '-',
    description: 'Inline styles applied to the host element.'
  }
];

function renderLines(value) {
  const lines = String(value || '').split(/\\n|\n/);
  return lines.map((line, i) => (
    <Fragment key={i}>
      {i > 0 && <br />}
      {line}
    </Fragment>
  ));
}

const FluidTextSmudgeDemo = () => {
  const [key, forceRerender] = useForceRerender();
  const { props, defaultProps, updateProp, updateProps, resetProps, hasChanges } = useComponentProps(DEFAULT_PROPS);
  const { preset, text, subtitle, fontSize, textColor, ...settings } = props;
  const ink = useColorModeValue('#111116', '#f4f4f7');
  const mutedInk = useColorModeValue('rgba(17, 17, 22, 0.56)', 'rgba(244, 244, 247, 0.56)');

  const applyPreset = value => {
    const base = Object.fromEntries(Object.keys(LOOK).map(name => [name, defaultProps[name]]));
    updateProps({ ...base, ...PRESETS[value], preset: value });
    forceRerender();
  };

  const headlineNodes = useMemo(() => renderLines(text), [text]);
  const resolvedColor = textColor || ink;

  return (
    <ComponentPropsProvider
      props={props}
      defaultProps={DEFAULT_PROPS}
      resetProps={resetProps}
      hasChanges={hasChanges}
      demoOnlyProps={['preset', 'subtitle', 'fontSize', 'textColor']}
    >
      <TabsLayout>
        <PreviewTab>
          <Box
            position="relative"
            className="demo-container"
            minH={460}
            p={8}
            overflow="hidden"
            display="flex"
            flexDirection="column"
            alignItems="center"
            justifyContent="center"
            textAlign="center"
            gap={6}
          >
            <Text
              fontSize="11px"
              fontWeight={600}
              letterSpacing="0.28em"
              textTransform="uppercase"
              color={mutedInk}
              pointerEvents="none"
              userSelect="none"
            >
              Whip your cursor fast across the typography
            </Text>

            <FluidTextSmudge
              key={`hero-${preset}-${key}`}
              as="h2"
              {...settings}
              style={{
                fontSize: `clamp(38px, 6.2vw, ${fontSize}px)`,
                fontWeight: 900,
                lineHeight: 0.92,
                letterSpacing: '-0.045em',
                color: resolvedColor,
                maxWidth: '14ch'
              }}
            >
              {headlineNodes}
            </FluidTextSmudge>

            <FluidTextSmudge
              key={`sub-${preset}-${key}`}
              as="p"
              {...settings}
              style={{
                fontSize: 'clamp(15px, 1.5vw, 18px)',
                fontWeight: 500,
                lineHeight: 1.5,
                letterSpacing: '-0.01em',
                color: mutedInk,
                maxWidth: '42ch'
              }}
            >
              {subtitle}
            </FluidTextSmudge>

            <RefreshButton onClick={forceRerender} />
          </Box>

          <Customize>
            <PreviewSelect title="Preset" options={PRESET_OPTIONS} value={preset} onChange={applyPreset} />
            <PreviewInput
              title="Headline"
              value={text}
              placeholder="FLUID\\nKINETICS"
              maxLength={40}
              onChange={v => updateProp('text', v)}
            />
            <PreviewColorPickerCustom
              title="Text Color"
              color={resolvedColor}
              onChange={v => updateProp('textColor', v)}
            />
            <PreviewColorPickerCustom
              title="Lead Fringe"
              color={settings.leadColor}
              onChange={v => updateProp('leadColor', v)}
            />
            <PreviewColorPickerCustom
              title="Trail Fringe"
              color={settings.trailColor}
              onChange={v => updateProp('trailColor', v)}
            />
            <PreviewSlider
              title="Font Size"
              min={44}
              max={132}
              step={2}
              value={fontSize}
              valueUnit="px"
              onChange={v => updateProp('fontSize', v)}
            />
            <PreviewSlider
              title="Smudge Strength"
              min={0.5}
              max={10}
              step={0.1}
              value={Number((settings.smudgeStrength * 1e6).toFixed(2))}
              onChange={v => updateProp('smudgeStrength', Number((v * 1e-6).toFixed(8)))}
            />
            <PreviewSlider
              title="Chromatic Fringe"
              min={0}
              max={0.5}
              step={0.01}
              value={settings.chromaticAberration}
              onChange={v => updateProp('chromaticAberration', v)}
            />
            <PreviewSlider
              title="Curl Vorticity"
              min={0}
              max={2}
              step={0.05}
              value={settings.curl}
              onChange={v => updateProp('curl', v)}
            />
            <PreviewSlider
              title="Dye Persistence"
              min={0.85}
              max={0.99}
              step={0.005}
              value={settings.densityDissipation}
              onChange={v => updateProp('densityDissipation', v)}
            />
            <PreviewSlider
              title="Velocity Retention"
              min={0.78}
              max={0.98}
              step={0.005}
              value={settings.velocityDissipation}
              onChange={v => updateProp('velocityDissipation', v)}
            />
            <PreviewSlider
              title="Splat Radius"
              min={0.2}
              max={2.5}
              step={0.05}
              value={settings.splatRadius}
              onChange={v => updateProp('splatRadius', v)}
            />
            <PreviewSwitch
              title="Enable on Touch"
              isChecked={settings.enableOnTouch}
              onChange={v => updateProp('enableOnTouch', v)}
            />
          </Customize>

          <PropTable data={propData} />
          <Dependencies dependencyList={['ogl']} />
        </PreviewTab>

        <CodeTab>
          <CodeExample codeObject={fluidTextSmudge} componentName="FluidTextSmudge" />
        </CodeTab>
      </TabsLayout>
    </ComponentPropsProvider>
  );
};

export default FluidTextSmudgeDemo;
