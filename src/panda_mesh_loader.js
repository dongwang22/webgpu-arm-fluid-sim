// ============================================================================
// Official Franka Emika Panda CAD Mesh Loader (assets/panda_links.bin)
// ============================================================================

export async function loadPandaCadMesh() {
  const [manRes, binRes] = await Promise.all([
    fetch('./assets/panda_manifest.json'),
    fetch('./assets/panda_links.bin'),
  ]);
  if (!manRes.ok || !binRes.ok) {
    throw new Error('Failed to load Franka Panda CAD assets');
  }
  const manifest = await manRes.json();
  const buf = await binRes.arrayBuffer();
  const header = new Uint32Array(buf, 0, 2);
  const nVerts = header[0];
  const nIndices = header[1];
  const vBytes = nVerts * 8 * 4;
  const vertices = new Float32Array(buf, 8, nVerts * 8);
  const indices = new Uint32Array(buf, 8 + vBytes, nIndices);

  return {
    vertices,
    indices,
    parts: manifest.parts,
  };
}

// Official Franka Emika Panda PBR material tuning per panda.xml material name
export function pandaMaterialParams(matName) {
  switch (matName) {
    case 'white':      return { metallic: 0.14, rough: 0.24, glow: 0.0 };
    case 'off_white':  return { metallic: 0.18, rough: 0.30, glow: 0.0 };
    case 'black':      return { metallic: 0.45, rough: 0.38, glow: 0.0 };
    case 'light_blue': return { metallic: 0.30, rough: 0.22, glow: 0.0 };
    case 'green':      return { metallic: 0.10, rough: 0.20, glow: 3.0 }; // Signature Panda LED!
    default:           return { metallic: 0.20, rough: 0.30, glow: 0.0 };
  }
}
