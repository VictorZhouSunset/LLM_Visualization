import React, { useState, useRef, useMemo } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Text, Billboard, Box, Sphere } from '@react-three/drei';
import * as THREE from 'three';

// Constants for our simplified LLM
const BATCH_SIZE = 2;
const SEQ_LEN = 6;
const EMBED_DIM = 8;
const HIDDEN_DIM = 16;
const VOCAB_SIZE = 12;

// Fixed input tokens for the 2 batches (values 0 to 11)
const INPUT_TOKENS = [
  [2, 7, 1, 8, 4, 11],
  [9, 0, 5, 10, 3, 6]
];

// Deterministic pseudo-random weight generator (0 to 1)
const getWeight = (seed1, seed2) => {
  const x = Math.sin(seed1 * 12.9898 + seed2 * 78.233) * 43758.5453;
  return x - Math.floor(x);
};

const getEmbeddingWeight = (tokenId, embedIndex) => {
  return getWeight(tokenId, embedIndex);
};

const getPseudoValue = (b, s, e, stepSeed) => {
  return getWeight(b * 13.1 + s * 5.3 + e * 2.9, stepSeed * 17.7);
};

// Helper to get color with specific depth (value 0 to 1)
const getColorWithDepth = (baseColorHex, value) => {
  const color = new THREE.Color(baseColorHex);
  const hsl = { h: 0, s: 0, l: 0 };
  color.getHSL(hsl);
  // Map value (0-1) to lightness (0.8 to 0.2)
  color.setHSL(hsl.h, hsl.s, 0.8 - value * 0.6);
  return color;
};

const STEPS = [
  { id: 0, name: 'Input Tokens', desc: 'Raw text is tokenized into integer IDs. We process them in batches. Here: Batch Size = 2, Sequence Length = 6.' },
  { id: 1, name: 'Token Embeddings', desc: 'Each token ID is mapped to a dense vector (Embedding Dimension = 8). This adds a 3rd dimension to our tensor.' },
  { id: 2, name: 'Q, K, V Projections', desc: 'Watch the animation to see how the embeddings are multiplied by weight matrices step-by-step to create Query (Q), Key (K), and Value (V) tensors.' },
  { id: 3, name: 'Attention Scores', desc: 'Q is multiplied by K-transpose to get attention scores (Seq x Seq). This shows how much each token attends to others.' },
  { id: 4, name: 'Attention Output', desc: 'Attention scores are multiplied by V to get the context-aware embeddings.' },
  { id: 5, name: 'Feed Forward Network', desc: 'The tensor passes through a linear layer (expanding to Hidden Dim = 16), an activation function, and another linear layer (back to 8).' },
  { id: 6, name: 'Logits (Output)', desc: 'Finally, the tensor is projected to the Vocabulary Size (12) to predict the probabilities for the NEXT token only (Sequence Length = 1).' }
];

const ParticleBurst = ({ color }) => {
  const groupRef = useRef();
  const particles = useMemo(() => {
    return Array.from({ length: 8 }).map(() => ({
      velocity: new THREE.Vector3((Math.random() - 0.5) * 6, (Math.random() - 0.5) * 6, (Math.random() - 0.5) * 6),
    }));
  }, []);

  useFrame((_, delta) => {
    if (groupRef.current) {
      groupRef.current.children.forEach((child, i) => {
        child.position.addScaledVector(particles[i].velocity, delta);
        child.scale.multiplyScalar(0.85);
        child.material.opacity *= 0.85;
      });
    }
  });

  return (
    <group ref={groupRef}>
      {particles.map((_, i) => (
        <mesh key={i}>
          <boxGeometry args={[0.3, 0.3, 0.3]} />
          <meshBasicMaterial color={color} transparent opacity={1} />
        </mesh>
      ))}
    </group>
  );
};

const TensorCube = ({ position, baseColor, isVisible, isHighlighted, opacity }) => {
  const matRef = useRef();
  const [justAppeared, setJustAppeared] = useState(false);
  const prevVisible = useRef(isVisible);

  React.useEffect(() => {
    if (isVisible && !prevVisible.current) {
      setJustAppeared(true);
      const timer = setTimeout(() => setJustAppeared(false), 600);
      return () => clearTimeout(timer);
    }
    prevVisible.current = isVisible;
  }, [isVisible]);

  useFrame((state) => {
    if (!matRef.current) return;
    if (isHighlighted) {
      const blink = (Math.sin(state.clock.elapsedTime * 20) + 1) / 2;
      matRef.current.emissiveIntensity = 0.2 + blink * 0.8;
      matRef.current.emissive.setHex(0xffffff);
      matRef.current.color.setHex(0xffffff);
    } else {
      matRef.current.emissiveIntensity = 0;
      matRef.current.emissive.setHex(0x000000);
      matRef.current.color.copy(baseColor);
    }
  });

  if (!isVisible && !justAppeared) return null;

  return (
    <group position={position}>
      {isVisible && (
        <mesh>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial 
            ref={matRef}
            color={baseColor} 
            transparent 
            opacity={opacity} 
            roughness={0.2}
            metalness={0.1}
          />
          <lineSegments>
            <edgesGeometry args={[new THREE.BoxGeometry(1, 1, 1)]} />
            <lineBasicMaterial color="#ffffff" transparent opacity={0.15 * opacity} />
          </lineSegments>
        </mesh>
      )}
      {justAppeared && <ParticleBurst color={baseColor} />}
    </group>
  );
};

const Tensor3D = ({ position, dimensions, color, label, opacity = 1, spacing = 1.2, getValue, visibleFn, highlightFn }) => {
  const [b, s, e] = dimensions;
  const cubes = [];
  const groupRef = useRef();
  
  useFrame((state, delta) => {
    if (groupRef.current) {
      groupRef.current.scale.lerp(new THREE.Vector3(1, 1, 1), 0.1);
    }
  });

  const batchGap = 0.8; // Smaller gap to separate batches along Z-axis

  const offsetX = (e * spacing) / 2 - spacing / 2;
  const offsetY = (s * spacing) / 2 - spacing / 2;
  const totalDepth = (b * spacing) + ((b - 1) * batchGap);
  const offsetZ = totalDepth / 2 - spacing / 2;

  const baseColor = new THREE.Color(color);

  for (let i = 0; i < b; i++) {
    for (let j = 0; j < s; j++) {
      for (let k = 0; k < e; k++) {
        const isVisible = visibleFn ? visibleFn(i, j, k) : true;
        if (!isVisible) continue;

        const isHighlighted = highlightFn ? highlightFn(i, j, k) : false;

        let cubeColor;
        if (getValue) {
          const val = getValue(i, j, k);
          cubeColor = getColorWithDepth(color, val);
        } else {
          // Make color variation highly dependent on batch (i) so batches look completely different
          const seed = i * 13.7 + j * 5.1 + k * 2.9;
          const variation = (Math.sin(seed) + Math.cos(seed * 1.3)) * 0.15;
          cubeColor = baseColor.clone().offsetHSL(0, 0, variation);
        }

        cubes.push(
          <TensorCube 
            key={`${i}-${j}-${k}`} 
            position={[
              k * spacing - offsetX, 
              offsetY - j * spacing, 
              -(i * spacing + i * batchGap) + offsetZ
            ]}
            baseColor={cubeColor}
            isVisible={isVisible}
            isHighlighted={isHighlighted}
            opacity={opacity}
          />
        );
      }
    }
  }

  return (
    <group position={position} ref={groupRef} scale={[0.01, 0.01, 0.01]}>
      {cubes}
      <Billboard position={[0, offsetY + 2, 0]}>
        {label && (
          <>
            <Text fontSize={1} color="white" anchorX="center" anchorY="bottom" outlineWidth={0.05} outlineColor="#000000">
              {label}
            </Text>
            <Text fontSize={0.5} position={[0, -0.7, 0]} color="#aaaaaa" anchorX="center" anchorY="bottom" outlineWidth={0.02} outlineColor="#000000">
              [{dimensions.join(' x ')}]
            </Text>
          </>
        )}
      </Billboard>
    </group>
  );
};

const ConnectionArrow = ({ start, end, color = "#ffffff", opacity = 0.4 }) => {
  const startVec = new THREE.Vector3(...start);
  const endVec = new THREE.Vector3(...end);
  const dir = new THREE.Vector3().subVectors(endVec, startVec);
  const length = dir.length();
  
  if (length === 0) return null;
  
  dir.normalize();
  
  const quaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);

  const coneHeight = 0.6;
  const conePos = endVec.clone().sub(dir.clone().multiplyScalar(coneHeight / 2));
  const lineEnd = endVec.clone().sub(dir.clone().multiplyScalar(coneHeight));

  return (
    <group>
      <line>
        <bufferGeometry attach="geometry" {...new THREE.BufferGeometry().setFromPoints([startVec, lineEnd])} />
        <lineBasicMaterial attach="material" color={color} transparent opacity={opacity} />
      </line>
      <mesh position={conePos} quaternion={quaternion}>
        <coneGeometry args={[0.2, coneHeight, 8]} />
        <meshBasicMaterial color={color} transparent opacity={opacity} />
      </mesh>
    </group>
  );
};

const ParameterMatrix = ({ position, dimensions, color, label, seedOffset = 0, visibleFn, highlightFn, opacity = 1 }) => {
  // dimensions: [cols, rows]
  return <Tensor3D 
    position={position} 
    dimensions={[1, dimensions[0], dimensions[1]]} 
    color={color} 
    label={label} 
    getValue={(b, s, e) => getWeight(s + seedOffset, e + seedOffset * 2)}
    visibleFn={visibleFn}
    highlightFn={highlightFn}
    opacity={opacity}
  />;
};

const EmbeddingDictionary = ({ position }) => {
  const cubes = [];
  const spacing = 1.2;
  const rows = VOCAB_SIZE; // 12
  const cols = EMBED_DIM; // 8
  
  const offsetX = (cols * spacing) / 2 - spacing / 2;
  const offsetY = (rows * spacing) / 2 - spacing / 2;

  // Vocab block (left)
  for (let i = 0; i < rows; i++) {
    const val = i / (VOCAB_SIZE - 1);
    const color = getColorWithDepth("#3b82f6", val);
    cubes.push(
      <mesh key={`vocab-${i}`} position={[-offsetX - 3, offsetY - i * spacing, 0]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial color={color} />
        <lineSegments>
          <edgesGeometry args={[new THREE.BoxGeometry(1, 1, 1)]} />
          <lineBasicMaterial color="#ffffff" transparent opacity={0.3} />
        </lineSegments>
      </mesh>
    );
    // Pointer right
    cubes.push(
      <ConnectionArrow key={`line-${i}`} start={[-offsetX - 2.5, offsetY - i * spacing, 0]} end={[-offsetX - 0.5, offsetY - i * spacing, 0]} color={color.getStyle()} opacity={0.6} />
    );
  }

  // Weights block (right)
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const val = getEmbeddingWeight(i, j);
      const color = getColorWithDepth("#8b5cf6", val);
      cubes.push(
        <mesh key={`weight-${i}-${j}`} position={[j * spacing - offsetX, offsetY - i * spacing, 0]}>
          <boxGeometry args={[1, 1, 1]} />
          <meshStandardMaterial color={color} transparent opacity={0.8} />
          <lineSegments>
            <edgesGeometry args={[new THREE.BoxGeometry(1, 1, 1)]} />
            <lineBasicMaterial color="#ffffff" transparent opacity={0.15} />
          </lineSegments>
        </mesh>
      );
    }
  }

  return (
    <group position={position}>
      {cubes}
      <Billboard position={[0, offsetY + 4.5, 0]}>
        <Text fontSize={1} color="white" anchorX="center" anchorY="bottom" outlineWidth={0.05} outlineColor="#000000">
          Embedding Dictionary
        </Text>
        <Text fontSize={0.5} position={[0, -0.7, 0]} color="#aaaaaa" anchorX="center" anchorY="bottom" outlineWidth={0.02} outlineColor="#000000">
          [12 Vocab x 8 Embed]
        </Text>
      </Billboard>
    </group>
  );
};

const MovingGroup = ({ position, children }) => {
  const groupRef = useRef();
  const targetPos = useMemo(() => new THREE.Vector3(...position), [position[0], position[1], position[2]]);
  
  React.useLayoutEffect(() => {
    if (groupRef.current) {
      groupRef.current.position.copy(new THREE.Vector3(...position));
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useFrame(() => {
    if (groupRef.current) {
      groupRef.current.position.lerp(targetPos, 0.08);
    }
  });

  return <group ref={groupRef}>{children}</group>;
};

const QKVAnimation = ({ isPlaying }) => {
  const [time, setTime] = useState(0);
  useFrame((_, delta) => {
    if (isPlaying) {
      setTime(t => Math.min(t + delta * 1.5, 32));
    }
  });

  const t = time;

  // Q Logic
  const qCol = Math.floor(t);
  const qRow = Math.floor(t - 8) + 1;
  
  const showQ = (b, s, e) => {
    if (t < 0) return false;
    if (t < 8) return b === 0 && s === 0 && e <= qCol;
    if (t < 13) return b === 0 && (s < qRow || (s === qRow));
    if (t < 14) return b === 0 || b === 1;
    return true;
  };

  const hlEmbed = (b, s, e) => {
    if (t >= 0 && t < 8) return b === 0 && s === 0;
    if (t >= 8 && t < 13) return b === 0 && s === qRow;
    if (t >= 13 && t < 14) return b === 1;
    if (t >= 17 && t < 18) return b === 0;
    if (t >= 18 && t < 19) return b === 1;
    if (t >= 22 && t < 23) return b === 0;
    if (t >= 23 && t < 24) return b === 1;
    return false;
  };

  const hlWq = (b, s, e) => {
    if (t >= 0 && t < 8) return e === qCol;
    if (t >= 8 && t < 14) return true;
    return false;
  };

  const hlWk = (b, s, e) => {
    if (t >= 17 && t < 19) return true;
    return false;
  };

  const hlWv = (b, s, e) => {
    if (t >= 22 && t < 24) return true;
    return false;
  };

  const showK = (b, s, e) => {
    if (t < 17) return false;
    if (t < 18) return b === 0;
    return true;
  };

  const showV = (b, s, e) => {
    if (t < 22) return false;
    if (t < 23) return b === 0;
    return true;
  };

  let qPos = [10, 0, 0];
  if (t >= 14 && t < 28) qPos = [-12, 12, -10];
  if (t >= 28) qPos = [-15, 0, 0];

  let kPos = [10, 0, 0];
  if (t >= 19 && t < 28) kPos = [0, 12, -10];
  if (t >= 28) kPos = [0, 0, 0];

  let vPos = [10, 0, 0];
  if (t >= 24 && t < 28) vPos = [12, 12, -10];
  if (t >= 28) vPos = [15, 0, 0];

  const showWq = t < 16;
  const showWk = t >= 16 && t < 21;
  const showWv = t >= 21;

  const fadeOpacity = t >= 26 ? Math.max(0, 1 - (t - 26)) : 1;

  return (
    <group>
      {/* Embeddings */}
      <Tensor3D position={[-15, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#8b5cf6" label="Embeddings" opacity={fadeOpacity} highlightFn={hlEmbed} getValue={(b, s, e) => getEmbeddingWeight(INPUT_TOKENS[b][s], e)} />
      
      {/* Signs */}
      <Billboard position={[-8, 0, 0]}>
        <Text fontSize={3} color="white" fillOpacity={fadeOpacity}>×</Text>
      </Billboard>
      <Billboard position={[4, 0, 0]}>
        <Text fontSize={3} color="white" fillOpacity={fadeOpacity}>=</Text>
      </Billboard>

      {/* Weights */}
      {showWq && <ParameterMatrix position={[-2, 0, 0]} dimensions={[EMBED_DIM, EMBED_DIM]} color="#ef4444" label="W_q" seedOffset={10} highlightFn={hlWq} opacity={fadeOpacity} />}
      {showWk && <ParameterMatrix position={[-2, 0, 0]} dimensions={[EMBED_DIM, EMBED_DIM]} color="#10b981" label="W_k" seedOffset={20} highlightFn={hlWk} opacity={fadeOpacity} />}
      {showWv && <ParameterMatrix position={[-2, 0, 0]} dimensions={[EMBED_DIM, EMBED_DIM]} color="#f59e0b" label="W_v" seedOffset={30} highlightFn={hlWv} opacity={fadeOpacity} />}

      {/* Answers */}
      <MovingGroup position={qPos}>
        <Tensor3D position={[0,0,0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#ef4444" label={t >= 13 ? "Query (Q)" : ""} visibleFn={showQ} getValue={(b, s, e) => getPseudoValue(b, s, e, 2.1)} />
      </MovingGroup>
      <MovingGroup position={kPos}>
        <Tensor3D position={[0,0,0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#10b981" label={t >= 18 ? "Key (K)" : ""} visibleFn={showK} getValue={(b, s, e) => getPseudoValue(b, s, e, 2.2)} />
      </MovingGroup>
      <MovingGroup position={vPos}>
        <Tensor3D position={[0,0,0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#f59e0b" label={t >= 23 ? "Value (V)" : ""} visibleFn={showV} getValue={(b, s, e) => getPseudoValue(b, s, e, 2.3)} />
      </MovingGroup>
    </group>
  );
};

const Scene = ({ step, isPlaying, animKey }) => {
  const groupRef = useRef();

  return (
    <group ref={groupRef}>
      {/* Step 0: Input Tokens */}
      {step === 0 && (
        <group>
          <Tensor3D 
            position={[0, 0, 0]} 
            dimensions={[BATCH_SIZE, SEQ_LEN, 1]} 
            color="#3b82f6" 
            label="Input Tokens" 
            getValue={(b, s, e) => INPUT_TOKENS[b][s] / (VOCAB_SIZE - 1)}
          />
          <EmbeddingDictionary position={[15, 15, -10]} />
        </group>
      )}

      {/* Step 1: Embeddings */}
      {step === 1 && (
        <Tensor3D 
          position={[0, 0, 0]} 
          dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} 
          color="#8b5cf6" 
          label="Embeddings" 
          getValue={(b, s, e) => getEmbeddingWeight(INPUT_TOKENS[b][s], e)}
        />
      )}

      {/* Step 2: Q, K, V */}
      {step === 2 && (
        <QKVAnimation key={`qkv-anim-${animKey}`} isPlaying={isPlaying} />
      )}

      {/* Step 3: Attention Scores */}
      {step === 3 && (
        <group>
          <Tensor3D position={[-12, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#ef4444" label="Q" opacity={0.3} getValue={(b, s, e) => getPseudoValue(b, s, e, 2.1)} />
          <Tensor3D position={[0, 12, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, SEQ_LEN]} color="#ec4899" label="Attention Scores (Q x K^T)" getValue={(b, s, e) => getPseudoValue(b, s, e, 3.1)} />
          <Tensor3D position={[12, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#10b981" label="K^T" opacity={0.3} getValue={(b, s, e) => getPseudoValue(b, s, e, 2.2)} />
          <ConnectionArrow start={[-12, 4, 0]} end={[-4, 12, 0]} />
          <ConnectionArrow start={[12, 4, 0]} end={[4, 12, 0]} />
        </group>
      )}

      {/* Step 4: Attention Output */}
      {step === 4 && (
        <group>
          <Tensor3D position={[-12, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, SEQ_LEN]} color="#ec4899" label="Scores" opacity={0.3} getValue={(b, s, e) => getPseudoValue(b, s, e, 3.1)} />
          <Tensor3D position={[0, 12, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#8b5cf6" label="Attention Output" getValue={(b, s, e) => getPseudoValue(b, s, e, 4.1)} />
          <Tensor3D position={[12, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#f59e0b" label="V" opacity={0.3} getValue={(b, s, e) => getPseudoValue(b, s, e, 2.3)} />
          <ConnectionArrow start={[-12, 4, 0]} end={[-4, 12, 0]} />
          <ConnectionArrow start={[12, 4, 0]} end={[4, 12, 0]} />
        </group>
      )}

      {/* Step 5: Feed Forward */}
      {step === 5 && (
        <group>
          <Tensor3D position={[-15, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#8b5cf6" label="Input" opacity={0.3} getValue={(b, s, e) => getPseudoValue(b, s, e, 4.1)} />
          <Tensor3D position={[0, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, HIDDEN_DIM]} color="#06b6d4" label="Hidden Layer (Expanded)" getValue={(b, s, e) => getPseudoValue(b, s, e, 5.1)} />
          <Tensor3D position={[15, 0, 0]} dimensions={[BATCH_SIZE, SEQ_LEN, EMBED_DIM]} color="#8b5cf6" label="Output" getValue={(b, s, e) => getPseudoValue(b, s, e, 5.2)} />
          <ConnectionArrow start={[-10, 0, 0]} end={[-6, 0, 0]} />
          <ConnectionArrow start={[6, 0, 0]} end={[10, 0, 0]} />
          <group position={[15, 15, -10]}>
            <ParameterMatrix position={[-8, 0, 0]} dimensions={[EMBED_DIM, HIDDEN_DIM]} color="#06b6d4" label="W_1" seedOffset={40} />
            <ParameterMatrix position={[8, 0, 0]} dimensions={[HIDDEN_DIM, EMBED_DIM]} color="#8b5cf6" label="W_2" seedOffset={50} />
          </group>
        </group>
      )}

      {/* Step 6: Logits */}
      {step === 6 && (
        <group>
          <Tensor3D position={[-10, 0, 0]} dimensions={[BATCH_SIZE, 1, EMBED_DIM]} color="#8b5cf6" label="Final Hidden State" opacity={0.3} getValue={(b, s, e) => getPseudoValue(b, s, e, 5.2)} />
          <Tensor3D position={[10, 0, 0]} dimensions={[BATCH_SIZE, 1, VOCAB_SIZE]} color="#14b8a6" label="Logits (Vocab Probs)" getValue={(b, s, e) => getPseudoValue(b, s, e, 6.1)} />
          <ConnectionArrow start={[-5, 0, 0]} end={[5, 0, 0]} />
          <group position={[15, 15, -10]}>
            <ParameterMatrix position={[0, 0, 0]} dimensions={[EMBED_DIM, VOCAB_SIZE]} color="#14b8a6" label="W_out" seedOffset={60} />
          </group>
        </group>
      )}
    </group>
  );
};

export default function LLMCanvas({ step, isPlaying, animKey }) {
  return (
    <div className="w-full h-full bg-gray-900">
      <Canvas camera={{ position: [0, 15, 25], fov: 45 }}>
        <color attach="background" args={['#111827']} />
        <ambientLight intensity={0.5} />
        <directionalLight position={[10, 10, 10]} intensity={1} />
        <pointLight position={[-10, -10, -10]} intensity={0.5} />
        <Scene step={step} isPlaying={isPlaying} animKey={animKey} />
        <OrbitControls 
          enablePan={true} 
          enableZoom={true} 
          enableRotate={true}
        />
        <gridHelper args={[50, 50, '#374151', '#1f2937']} position={[0, -10, 0]} />
      </Canvas>
    </div>
  );
}

export { STEPS };
