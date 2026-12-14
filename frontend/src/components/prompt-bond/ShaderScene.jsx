import React from 'react';
import { useThree } from '@react-three/fiber';
import { ShaderGradient, ShaderGradientCanvas } from '@shadergradient/react';
import 'three';

const shared = {
  control: 'props',
  cAzimuthAngle: 180,
  envPreset: 'city',
  grain: 'on',
  lightType: '3d',
  reflection: 0.1,
  positionY: 0,
  positionZ: 0,
  range: 'disabled',
  rangeStart: 0,
  rangeEnd: 40,
  shader: 'defaults',
  wireframe: false,
  toggleAxis: false,
};

const sourcePresets = {
  dark: {
    ...shared,
    brightness: 1,
    cDistance: 2.8,
    cPolarAngle: 80,
    cameraZoom: 9.1,
    color1: '#606080',
    color2: '#8d7dca',
    color3: '#212121',
    positionX: 0,
    rotationX: 50,
    rotationY: 0,
    rotationZ: -60,
    type: 'waterPlane',
    uAmplitude: 0,
    uDensity: 1.5,
    uFrequency: 0,
    uSpeed: 0.3,
    uStrength: 1.5,
    uTime: 8,
  },
  light: {
    ...shared,
    brightness: 1.2,
    cDistance: 2.9,
    cPolarAngle: 120,
    cameraZoom: 1,
    color1: '#ebedff',
    color2: '#f3f2f8',
    color3: '#dbf8ff',
    grain: 'off',
    positionX: 0,
    positionY: 1.8,
    rotationX: 0,
    rotationY: 0,
    rotationZ: -90,
    type: 'waterPlane',
    uAmplitude: 0,
    uDensity: 1,
    uFrequency: 5.5,
    uSpeed: 0.3,
    uStrength: 3,
    uTime: 0.2,
    zoomOut: true,
  },
};

const sceneOverrides = {
  light: {
    zoomOut: false,
    positionY: 0,
    cDistance: 1.5,
    enableTransition: false,
    uSpeed: 0.1,
    uStrength: 1.2,
  },
  dark: {
    color1: '#4a4364',
    color2: '#8E80BC',
    color3: '#2b2836',
    cDistance: 2.4,
    grain: 'off',
    brightness: 0.9,
    uSpeed: 0.1,
    uStrength: 1.1,
  },
};

function FramePolicy({ moving, mode }) {
  const setFrameloop = useThree((s) => s.setFrameloop);
  const invalidate = useThree((s) => s.invalidate);

  React.useEffect(() => {
    setFrameloop(moving ? 'always' : 'demand');
    invalidate();
  }, [moving, mode, setFrameloop, invalidate]);

  return null;
}

function ShaderScene({ mode, moving, envBasePath, original = false }) {
  return (
    <ShaderGradientCanvas
      style={{ position: 'absolute', inset: 0 }}
      pixelDensity={1}
      fov={45}
      pointerEvents="none"
      powerPreference="low-power"
      lazyLoad={false}
      envBasePath={envBasePath}
    >
      <ShaderGradient
        {...sourcePresets[mode]}
        {...(original ? {} : sceneOverrides[mode])}
        animate="on"
      />
      <FramePolicy moving={moving} mode={mode} />
    </ShaderGradientCanvas>
  );
}

class ShaderBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(error) {
    console.warn('Shader background unavailable; using the still colour field.', error);
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

export function BondField({ mode, moving }) {
  const [painted, setPainted] = React.useState(false);

  React.useEffect(() => {
    let second = 0;
    let idle = 0;
    const first = requestAnimationFrame(() => {
      second = requestAnimationFrame(() => {
        if ('requestIdleCallback' in window) {
          idle = window.requestIdleCallback(() => setPainted(true), { timeout: 500 });
        } else {
          setPainted(true);
        }
      });
    });
    return () => {
      cancelAnimationFrame(first);
      cancelAnimationFrame(second);
      if (idle && 'cancelIdleCallback' in window) window.cancelIdleCallback(idle);
    };
  }, []);

  return (
    <div aria-hidden="true" className="bond-background" data-mode={mode} data-moving={moving}>
      {painted && (
        <ShaderBoundary>
          <ShaderScene mode={mode} moving={moving} />
        </ShaderBoundary>
      )}
    </div>
  );
}
