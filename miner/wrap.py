"""Turn a generated module into the submitted one: centred, uniformly scaled, low objects tilted.

The model writes a module that exports `generate(THREE)` and builds the object at any natural size.
Its export is renamed and called from our own `generate`, which:

1. tilts a low object (height under half its width or depth, and not long and thin) by 15 degrees
   about X so its top faces the judge's front cameras, as the object is usually seen in the photo;
2. centres the result on the origin and scales it by one factor so that, measured exactly as the validator
   measures it (non-precise Box3.setFromObject), it fills 99% of the [-0.5, 0.5] cube.

Rotation and uniform scaling only: the object's shape and proportions are unchanged.
"""

from __future__ import annotations

import re

TILT_DEGREES = 15
LOW = 0.5  # height < LOW * max(width, depth)
THIN = 0.25  # long thin objects (narrow side < THIN * long side) stay level
FILL = 0.99

WRAPPER = """
function __bounds404(THREE, root) {
  // World-space box of everything drawn. Meshes, lines and points: every vertex. InstancedMesh: the corners
  // of the geometry's own box under each instance matrix (never smaller than the true box). Box3.setFromObject
  // is not used: it can rely on cached or stale bounding boxes.
  root.updateMatrixWorld(true);
  const box = new THREE.Box3(), point = new THREE.Vector3(), matrix = new THREE.Matrix4();
  root.traverse((node) => {
    const geometry = node.geometry;
    const position = geometry && geometry.attributes ? geometry.attributes.position : undefined;
    if (!position || node.visible === false) return;
    if (node.isInstancedMesh) {
      geometry.computeBoundingBox();
      const g = geometry.boundingBox;
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, matrix);
        matrix.premultiply(node.matrixWorld);
        for (let c = 0; c < 8; c++) {
          point.set(c & 1 ? g.max.x : g.min.x, c & 2 ? g.max.y : g.min.y, c & 4 ? g.max.z : g.min.z).applyMatrix4(matrix);
          box.expandByPoint(point);
        }
      }
    } else {
      for (let k = 0; k < position.count; k++) {
        box.expandByPoint(point.fromBufferAttribute(position, k).applyMatrix4(node.matrixWorld));
      }
    }
  });
  return box;
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__model(THREE));
  const level = __bounds404(THREE, root).getSize(new THREE.Vector3());
  const long = Math.max(level.x, level.z), narrow = Math.min(level.x, level.z);
  if (level.y < %(low)s * long && narrow >= %(thin)s * long) {
    root.rotation.x = %(tilt)s * Math.PI / 180;
  }
  // Fit with exactly the validator's measurement (render-service-js post-validate.js: non-precise
  // Box3.setFromObject), which boxes each part's own box after rotation and so can exceed the true extent.
  root.traverse((node) => {  // drop cached boxes so we and the validator both measure fresh ones
    if (node.geometry) node.geometry.boundingBox = null;
    if (node.isInstancedMesh) node.boundingBox = null;
  });
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = %(fill)s / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
""" % {"low": LOW, "thin": THIN, "tilt": TILT_DEGREES, "fill": FILL}

_EXPORT = re.compile(r"export\s+default\s+function\s+generate\s*\(")
_FENCE = re.compile(r"```(?:javascript|js)?\s*\n([\s\S]*?)\n```")


def extract(text: str) -> str | None:
    """The JavaScript module in a model reply: the last fenced block, else the whole reply."""
    blocks = _FENCE.findall(text)
    source = (blocks[-1] if blocks else text).strip()
    return source if _EXPORT.search(source) else None


def wrap(source: str) -> str:
    """Rename the model's `export default function generate(` and append our generate."""
    if source.count("export default") != 1:
        raise ValueError("module must have exactly one default export")
    body = _EXPORT.sub("function __model(", source, count=1)
    return body.rstrip() + "\n" + WRAPPER


def unwrap(wrapped: str) -> str:
    """The model's own module (what rewrites work on) from a wrapped one."""
    body = wrapped.split("\nfunction __bounds404(THREE, root) {", 1)[0]
    return body.replace("function __model(", "export default function generate(", 1).rstrip() + "\n"


def fallback(color: str = "8a8a8a") -> str:
    """A plain valid module, used only if every generation attempt failed."""
    return wrap(
        "export default function generate(THREE) {\n"
        f"  const material = new THREE.MeshStandardMaterial({{ color: 0x{color}, roughness: 0.6 }});\n"
        "  return new THREE.Mesh(new THREE.SphereGeometry(0.5, 48, 32), material);\n"
        "}\n"
    )
