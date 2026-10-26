import * as THREE from "three";

// three.js builders and the palette shared by the 3D skeleton and the 2D
// annotation overlay.
export function createConicalBone(start, end, color = 0xffffff) {
  const direction = new THREE.Vector3().subVectors(end, start);
  const length = direction.length();

  const radiusTop = 0.02;
  const radiusBottom = 0.006;

  const geometry = new THREE.CylinderGeometry(
    radiusBottom,
    radiusTop,
    length,
    12,
    1,
    false
  );

  const material = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.4,
    metalness: 0.1
  });

  const bone = new THREE.Mesh(geometry, material);

  const midpoint = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
  bone.position.copy(midpoint);

  bone.quaternion.setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    direction.normalize()
  );

  return bone;
}

export const KEYPOINT_RADIUS = 0.025;
export const KEYPOINT_DEFAULT_COLOR = 0xd4dde4;
export const KEYPOINT_HIGHLIGHT_COLOR = "#4da3ff";
export const ANNOTATION_PRIMARY_COLOR = "#4da3ff";
export const ANNOTATION_SECONDARY_COLOR = "#8bbdff";
export const ANNOTATION_BONE_COLOR = "#8fa3b0";

export function createKeypoint(position, color = KEYPOINT_DEFAULT_COLOR) {
  const geometry = new THREE.SphereGeometry(KEYPOINT_RADIUS, 20, 20);
  const material = new THREE.MeshStandardMaterial({
    color,
    emissive: color,
    emissiveIntensity: 0.25
  });

  const sphere = new THREE.Mesh(geometry, material);
  sphere.position.copy(position);
  return sphere;
}

export const createAxisGizmo = () => {
  const group = new THREE.Group();
  const axisMeshes = [];

  const shaftLen = 0.25;
  const coneLen = 0.08;
  const shaftRadius = 0.012;
  const coneRadius = 0.03;

  const shaftGeo = new THREE.CylinderGeometry(shaftRadius, shaftRadius, shaftLen, 12);
  const coneGeo = new THREE.ConeGeometry(coneRadius, coneLen, 12);

  const buildAxis = (color, axis) => {
    const axisGroup = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.1 });

    const shaft = new THREE.Mesh(shaftGeo, mat);
    shaft.position.y = shaftLen / 2;
    const cone = new THREE.Mesh(coneGeo, mat);
    cone.position.y = shaftLen + coneLen / 2;

    axisGroup.add(shaft);
    axisGroup.add(cone);

    if (axis === "x") axisGroup.rotation.z = -Math.PI / 2;
    if (axis === "z") axisGroup.rotation.x = Math.PI / 2;

    axisGroup.traverse((node) => {
      if (node.isMesh) {
        node.userData.isAxis = true;
        node.userData.axis = axis;
        axisMeshes.push(node);
      }
    });

    group.add(axisGroup);
  };

  buildAxis(0xff4d4d, "x");
  buildAxis(0x4dff4d, "y");
  buildAxis(0x4d7bff, "z");

  return { group, axisMeshes };
};
