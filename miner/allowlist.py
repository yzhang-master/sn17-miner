"""The THREE.* names the validator allows (output specification, three@0.183.2), checked before rendering."""

from __future__ import annotations

import re

ALLOWED = frozenset("""
BufferGeometry BufferAttribute InterleavedBuffer InterleavedBufferAttribute Float32BufferAttribute
Uint8BufferAttribute Uint16BufferAttribute Uint32BufferAttribute Int8BufferAttribute Int16BufferAttribute
Int32BufferAttribute BoxGeometry SphereGeometry CylinderGeometry CapsuleGeometry ConeGeometry TorusGeometry
TorusKnotGeometry PlaneGeometry CircleGeometry RingGeometry TetrahedronGeometry OctahedronGeometry
DodecahedronGeometry IcosahedronGeometry PolyhedronGeometry ExtrudeGeometry LatheGeometry ShapeGeometry
TubeGeometry EdgesGeometry WireframeGeometry
MeshStandardMaterial MeshPhysicalMaterial MeshBasicMaterial PointsMaterial LineBasicMaterial LineDashedMaterial
DataTexture
Vector2 Vector3 Vector4 Matrix3 Matrix4 Quaternion Euler Box2 Box3 Sphere Plane Ray Line3 Triangle Spherical
Cylindrical Color MathUtils
Curve CurvePath Shape Path CatmullRomCurve3 CubicBezierCurve3 LineCurve3 QuadraticBezierCurve3 EllipseCurve
ArcCurve LineCurve SplineCurve QuadraticBezierCurve CubicBezierCurve
Object3D Group Mesh InstancedMesh Line LineSegments Points
SRGBColorSpace LinearSRGBColorSpace NoColorSpace FrontSide BackSide DoubleSide NormalBlending AdditiveBlending
SubtractiveBlending MultiplyBlending NoBlending NearestFilter LinearFilter NearestMipmapNearestFilter
LinearMipmapNearestFilter NearestMipmapLinearFilter LinearMipmapLinearFilter RepeatWrapping ClampToEdgeWrapping
MirroredRepeatWrapping RGBAFormat RGBFormat RGFormat RedFormat LuminanceFormat UnsignedByteType HalfFloatType
FloatType StaticDrawUsage DynamicDrawUsage StreamDrawUsage
""".split())
FORBIDDEN_MATH_UTILS = ("seededRandom", "generateUUID")

_THREE_NAME = re.compile(r"\bTHREE\s*\.\s*([A-Za-z_$][\w$]*)(?:\s*\.\s*([A-Za-z_$][\w$]*))?")


def disallowed(source: str) -> list[str]:
    """THREE.* names the validator would reject, in order of first use."""
    found: list[str] = []
    for name, member in _THREE_NAME.findall(source):
        bad = name if name not in ALLOWED else (f"MathUtils.{member}" if name == "MathUtils" and member in FORBIDDEN_MATH_UTILS else "")
        if bad and bad not in found:
            found.append(bad)
    return found


PROMPT_TEXT = """## Allowed Three.js API (anything else is rejected before rendering)
- Geometry: BufferGeometry and the *BufferAttribute types, every primitive geometry (Box, Sphere, Cylinder, Capsule,
  Cone, Torus, TorusKnot, Plane, Circle, Ring, the polyhedra), ExtrudeGeometry, LatheGeometry, ShapeGeometry,
  TubeGeometry, EdgesGeometry, WireframeGeometry.
- Materials: MeshStandardMaterial, MeshPhysicalMaterial, MeshBasicMaterial, PointsMaterial, LineBasicMaterial,
  LineDashedMaterial. Textures: DataTexture only, generated in code.
- Math: Vector2/3/4, Matrix3/4, Quaternion, Euler, Box2/3, Sphere, Plane, Ray, Line3, Triangle, Spherical,
  Cylindrical, Color, MathUtils (not seededRandom or generateUUID). Curves: Curve, CurvePath, Shape, Path,
  CatmullRomCurve3, CubicBezierCurve3, LineCurve3, QuadraticBezierCurve3, EllipseCurve, ArcCurve, LineCurve,
  SplineCurve, QuadraticBezierCurve, CubicBezierCurve. Objects: Object3D, Group, Mesh, InstancedMesh, Line,
  LineSegments, Points. Plus the usual side, blending, filter, wrapping, format, type and colour-space constants.
- NOT allowed: environment or reflection maps (envMap, EquirectangularReflectionMapping, CubeTexture, PMREMGenerator),
  CanvasTexture or any other texture class, loaders, ShaderMaterial, MeshLambert/Phong materials, animation, skinning.
  Make metal, glass and gems look right with colour, metalness, roughness, clearcoat, opacity and faceted
  geometry instead."""
