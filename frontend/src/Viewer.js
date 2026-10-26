import React, { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader";

export default function Viewer() {
  console.log("✅ Viewer component mounted");
  const mountRef = useRef(null);
  const navigate = useNavigate();

  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const loaderRef = useRef(null);
  const modelsRef = useRef({});
  const currentModelRef = useRef(null);
  // const skeletonRef = useRef(null);
  // const jointsDataRef = useRef(null);
  const rotationRef = useRef({ x: 0, y: 0, z: 0 });
  const isDraggingRef = useRef(false);
  const previousMouseRef = useRef({ x: 0, y: 0 });
  const overlayCanvasRef = useRef(null);
  const overlayContextRef = useRef(null);

  const [people, setPeople] = useState([]);
  const [selectedPerson, setSelectedPerson] = useState(null);
  const [frames, setFrames] = useState([]);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [loadingProgress, setLoadingProgress] = useState(0);
  const [isLoadingFrames, setIsLoadingFrames] = useState(false);
  const [selectedShot, setSelectedShot] = useState("");
  const [selectedHandedness, setSelectedHandedness] = useState("");
  const [selectedView, setSelectedView] = useState("");
  const [heightCm, setHeightCm] = useState("");
  const [weightKg, setWeightKg] = useState("");
  const [showProjectionOverlay, setShowProjectionOverlay] = useState(false);

  // const [showSkeleton, setShowSkeleton] = useState(true);

  // // MHR Parent structure (after removing virtual root)
  // const MHR_PARENTS = [
  //   -1,  // 0 pelvis (root)
  //    0,  // 1 left_hip
  //    0,  // 2 right_hip
  //    0,  // 3 spine1
  //    1,  // 4 left_knee
  //    2,  // 5 right_knee
  //    3,  // 6 spine2
  //    4,  // 7 left_ankle
  //    5,  // 8 right_ankle
  //    6,  // 9 spine3
  //    7,  // 10 left_foot
  //    8,  // 11 right_foot
  //    9,  // 12 neck
  //   12,  // 13 head
  //    9,  // 14 left_clavicle
  //    9,  // 15 right_clavicle
  //   14,  // 16 left_shoulder
  //   15,  // 17 right_shoulder
  //   16,  // 18 left_elbow
  //   17,  // 19 right_elbow
  //   18,  // 20 left_wrist
  //   19,  // 21 right_wrist
  //   20,  // 22 left_hand
  //   21,  // 23 right_hand
  //   22,  // 24 left_finger1
  //   22,  // 25 left_finger2
  //   22,  // 26 left_finger3
  //   23,  // 27 right_finger1
  //   23,  // 28 right_finger2
  //   23,  // 29 right_finger3
  //   13,  // 30 jaw
  //   13,  // 31 left_eye
  //   13,  // 32 right_eye
  // ];

  // // Build bone list from parent array
  // const buildBones = (parents, maxJoints) => {
  //   const bones = [];
  //   for (let child = 0; child < Math.min(parents.length, maxJoints); child++) {
  //     const parent = parents[child];
  //     if (parent >= 0 && parent < maxJoints) {
  //       bones.push([parent, child]);
  //     }
  //   }
  //   return bones;
  // };

  const API = "https://bitty-justice-unadvised.ngrok-free.dev";

  // Load people list
  useEffect(() => {
    console.log("Calling API:", `${API}/people`);

    fetch(`${API}/people`, {
      headers: {
        'ngrok-skip-browser-warning': 'true'
      }
    })
      .then(res => {
        console.log("Response:", res);
        return res.json();
      })
      .then(data => {
        console.log("People:", data);
        setPeople(data);
      })
      .catch(err => {
        console.error("API error:", err);
      });
  }, []);

  // Init Three.js once
  useEffect(() => {
    if (mountRef.current) {
      initThree();
      setupMouseControls();
    }

    const handleResize = () => {
      if (cameraRef.current && rendererRef.current && mountRef.current) {
        const width = mountRef.current.clientWidth;
        const height = mountRef.current.clientHeight;
        
        cameraRef.current.aspect = width / height;
        cameraRef.current.updateProjectionMatrix();
        rendererRef.current.setSize(width, height);

        // Resize overlay canvas
        if (overlayCanvasRef.current) {
          overlayCanvasRef.current.width = width;
          overlayCanvasRef.current.height = height;
        }
      }
    };

    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  // Load frames for selected person
  useEffect(() => {
    if (!selectedPerson) return;

    modelsRef.current = {};
    setCurrentFrame(0);
    setIsLoadingFrames(true);
    setLoadingProgress(0);
    
    rotationRef.current = { x: -45, y: 0, z: 0 };

    fetch(`${API}/person/${selectedPerson}`, {
      headers: {
        'ngrok-skip-browser-warning': 'true'
      }
    })
      .then(res => res.json())
      .then(async (data) => {
        console.log("Frames loaded:", data);
        setFrames(data);
        
        // const jointsResponse = await fetch(`${API}/person/${selectedPerson}/joints`, {
        //   headers: {
        //     'ngrok-skip-browser-warning': 'true'
        //   }
        // });
        // const jointsData = await jointsResponse.json();
        // jointsDataRef.current = jointsData;
        // console.log("Joints data loaded:", jointsData);
        
        await loadAllFrames(data);
        setIsLoadingFrames(false);
      })
      .catch(err => {
        console.error("Frames error:", err);
        setIsLoadingFrames(false);
      });
  }, [selectedPerson]);

  // Display current frame
  useEffect(() => {
    if (frames.length > 0 && !isLoadingFrames) {
      displayFrame(currentFrame);
    }
  }, [currentFrame, frames, isLoadingFrames]); // removed showSkeleton dependency

  // ===== 3D to 2D PROJECTION SYSTEM =====
  
  /**
   * Project 3D point to 2D screen coordinates using camera intrinsics
   * @param {Array} point3d - [X, Y, Z] world coordinates
   * @param {THREE.Camera} camera - Three.js camera
   * @param {number} canvasWidth - Overlay canvas width
   * @param {number} canvasHeight - Overlay canvas height
   * @param {Array} K - Camera intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
   * @returns {Object} {u, v, inFrame} - 2D coordinates and visibility flag
   */
  const projectPoint = (point3d, camera, canvasWidth, canvasHeight, K) => {
    const [X, Y, Z] = point3d;

    // If point is behind camera, it's not visible
    if (Z <= 0) {
      return { u: 0, v: 0, inFrame: false };
    }

    // Project using camera intrinsics matrix K
    const u = K[0][0] * X / Z + K[0][2];
    const v = K[1][1] * Y / Z + K[1][2];

    // Check if projected point is within canvas bounds
    const inFrame = u >= 0 && u < canvasWidth && v >= 0 && v < canvasHeight;

    return { 
      u: Math.round(u), 
      v: Math.round(v), 
      inFrame,
      depth: Z
    };
  };

  /**
   * Get default camera intrinsics for the current view
   * @returns {Array} 3x3 intrinsic matrix K
   */
  const getDefaultIntrinsics = (canvasWidth, canvasHeight) => {
    // Default camera parameters (can be customized)
    const fx = canvasWidth * 0.8;  // focal length x
    const fy = canvasHeight * 0.8; // focal length y
    const cx = canvasWidth / 2;    // principal point x
    const cy = canvasHeight / 2;   // principal point y

    return [
      [fx, 0, cx],
      [0, fy, cy],
      [0, 0, 1]
    ];
  };

  /**
   * Draw a point on the overlay canvas
   * @param {number} u - 2D x coordinate
   * @param {number} v - 2D y coordinate
   * @param {string} color - CSS color
   * @param {number} radius - Point radius in pixels
   * @param {string} label - Optional label text
   */
  const drawProjectedPoint = (u, v, color = "#00ff00", radius = 5, label = "") => {
    if (!overlayContextRef.current) return;

    const ctx = overlayContextRef.current;

    // Draw filled circle
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(u, v, radius, 0, 2 * Math.PI);
    ctx.fill();

    // Draw circle outline
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(u, v, radius, 0, 2 * Math.PI);
    ctx.stroke();

    // Draw label if provided
    if (label) {
      ctx.fillStyle = color;
      ctx.font = "12px Arial";
      ctx.fillText(label, u + radius + 5, v - radius - 5);
    }
  };

  /**
   * Draw a line between two projected points
   * @param {number} x1 - First point x coordinate
   * @param {number} y1 - First point y coordinate
   * @param {number} x2 - Second point x coordinate
   * @param {number} y2 - Second point y coordinate
   * @param {string} color - CSS color
   * @param {number} lineWidth - Line width in pixels
   */
  const drawLine = (x1, y1, x2, y2, color = "#00ff00", lineWidth = 2) => {
    if (!overlayContextRef.current) return;

    const ctx = overlayContextRef.current;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };

  /**
   * Clear the overlay canvas
   */
  const clearOverlay = () => {
    if (overlayContextRef.current && overlayCanvasRef.current) {
      overlayContextRef.current.clearRect(
        0, 
        0, 
        overlayCanvasRef.current.width, 
        overlayCanvasRef.current.height
      );
    }
  };

  /**
   * Project 3D skeleton joints to 2D and draw them
   * @param {Array} joints - Array of [X, Y, Z] joint positions
   * @param {Array} bones - Array of [parentIdx, childIdx] bone connections
   * @param {Array} K - Camera intrinsic matrix
   */
  const drawSkeletonProjection = (joints, bones = [], K = null) => {
    if (!overlayCanvasRef.current || !joints || joints.length === 0) return;

    const canvas = overlayCanvasRef.current;
    K = K || getDefaultIntrinsics(canvas.width, canvas.height);

    // Project all joints
    const projectedJoints = joints.map((joint, idx) => ({
      ...projectPoint(joint, cameraRef.current, canvas.width, canvas.height, K),
      idx
    }));

    // Draw bones first (so they appear behind joints)
    if (bones.length > 0) {
      bones.forEach(([parentIdx, childIdx]) => {
        const parent = projectedJoints[parentIdx];
        const child = projectedJoints[childIdx];

        if (parent && child && parent.inFrame && child.inFrame) {
          drawLine(parent.u, parent.v, child.u, child.v, "#00aa00", 2);
        }
      });
    }

    // Draw joints
    projectedJoints.forEach((joint) => {
      if (joint.inFrame) {
        drawProjectedPoint(joint.u, joint.v, "#00ff00", 4);
      }
    });
  };

  /**
   * Project a single 3D point to 2D and draw it
   * @param {Array} point - [X, Y, Z] coordinates
   * @param {string} color - CSS color
   * @param {number} radius - Point radius
   * @param {string} label - Optional label
   * @param {Array} K - Camera intrinsic matrix
   */
  const drawPointProjection = (point, color = "#00ff00", radius = 5, label = "", K = null) => {
    if (!overlayCanvasRef.current) return;

    const canvas = overlayCanvasRef.current;
    K = K || getDefaultIntrinsics(canvas.width, canvas.height);

    const proj = projectPoint(point, cameraRef.current, canvas.width, canvas.height, K);

    if (proj.inFrame) {
      drawProjectedPoint(proj.u, proj.v, color, radius, label);
    }
  };

  /**
   * Example: Project a 3D bounding box to 2D
   * Demonstrates how to use the projection functions
   */
  const drawBoundingBoxProjection = (minCorner, maxCorner, K = null) => {
    if (!overlayCanvasRef.current) return;

    const canvas = overlayCanvasRef.current;
    K = K || getDefaultIntrinsics(canvas.width, canvas.height);

    // Define 8 corners of the bounding box
    const corners = [
      [minCorner[0], minCorner[1], minCorner[2]], // 0: min min min
      [maxCorner[0], minCorner[1], minCorner[2]], // 1: max min min
      [maxCorner[0], maxCorner[1], minCorner[2]], // 2: max max min
      [minCorner[0], maxCorner[1], minCorner[2]], // 3: min max min
      [minCorner[0], minCorner[1], maxCorner[2]], // 4: min min max
      [maxCorner[0], minCorner[1], maxCorner[2]], // 5: max min max
      [maxCorner[0], maxCorner[1], maxCorner[2]], // 6: max max max
      [minCorner[0], maxCorner[1], maxCorner[2]], // 7: min max max
    ];

    // Define edges of the box (as index pairs)
    const edges = [
      // Bottom face
      [0, 1], [1, 2], [2, 3], [3, 0],
      // Top face
      [4, 5], [5, 6], [6, 7], [7, 4],
      // Vertical edges
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    // Project all corners
    const projectedCorners = corners.map((corner) =>
      projectPoint(corner, cameraRef.current, canvas.width, canvas.height, K)
    );

    // Draw edges
    edges.forEach(([i, j]) => {
      const p1 = projectedCorners[i];
      const p2 = projectedCorners[j];
      if (p1.inFrame && p2.inFrame) {
        drawLine(p1.u, p1.v, p2.u, p2.v, "#ffaa00", 2);
      }
    });

    // Draw corners as points
    projectedCorners.forEach((corner) => {
      if (corner.inFrame) {
        drawProjectedPoint(corner.u, corner.v, "#ffaa00", 3);
      }
    });
  };

  const initThree = () => {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a1a);

    const width = mountRef.current.clientWidth;
    const height = mountRef.current.clientHeight;

    const camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
    camera.position.set(0, 1.2, 3);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setClearColor(0x1a1a1a);

    if (mountRef.current) {
      mountRef.current.innerHTML = '';
      mountRef.current.appendChild(renderer.domElement);
    }

    const gridHelper = new THREE.GridHelper(10, 10, 0x444444, 0x222222);
    scene.add(gridHelper);

    const axesHelper = new THREE.AxesHelper(5);
    scene.add(axesHelper);

    scene.add(new THREE.AmbientLight(0xffffff, 1.5));

    const dir1 = new THREE.DirectionalLight(0xffffff, 1.2);
    dir1.position.set(3, 5, 2);
    scene.add(dir1);

    const dir2 = new THREE.DirectionalLight(0xffffff, 0.8);
    dir2.position.set(-3, 2, -2);
    scene.add(dir2);

    sceneRef.current = scene;
    cameraRef.current = camera;
    rendererRef.current = renderer;
    loaderRef.current = new GLTFLoader();

    // Initialize overlay canvas for 2D projections
    if (!overlayCanvasRef.current && mountRef.current) {
      const overlayCanvas = document.createElement("canvas");
      overlayCanvas.width = width;
      overlayCanvas.height = height;
      overlayCanvas.style.position = "absolute";
      overlayCanvas.style.top = "0";
      overlayCanvas.style.left = "0";
      overlayCanvas.style.cursor = "inherit";
      overlayCanvasRef.current = overlayCanvas;
      overlayContextRef.current = overlayCanvas.getContext("2d");
      
      // Mount overlay canvas to the same container
      mountRef.current.appendChild(overlayCanvas);
      console.log("✅ Overlay canvas initialized");
    }

    console.log("✅ Three.js scene initialized");
    animate();
  };

  const animate = () => {
    requestAnimationFrame(animate);
    if (rendererRef.current && sceneRef.current && cameraRef.current) {
      rendererRef.current.render(sceneRef.current, cameraRef.current);
    }
  };

  const setupMouseControls = () => {
    const canvas = rendererRef.current?.domElement;
    if (!canvas) return;

    const onMouseDown = (e) => {
      isDraggingRef.current = true;
      previousMouseRef.current = { x: e.clientX, y: e.clientY };
    };

    const onMouseMove = (e) => {
      if (!isDraggingRef.current || !currentModelRef.current) return;

      const deltaX = e.clientX - previousMouseRef.current.x;
      const deltaY = e.clientY - previousMouseRef.current.y;

      rotationRef.current.y += deltaX * 0.01;
      rotationRef.current.x += deltaY * 0.01;

      currentModelRef.current.rotation.y = rotationRef.current.y;
      currentModelRef.current.rotation.x = rotationRef.current.x;
      currentModelRef.current.rotation.z = rotationRef.current.z;

      previousMouseRef.current = { x: e.clientX, y: e.clientY };
    };

    const onMouseUp = () => {
      isDraggingRef.current = false;
    };

    const onWheel = (e) => {
      e.preventDefault();
      if (!currentModelRef.current) return;

      rotationRef.current.z += e.deltaY * 0.001;
      currentModelRef.current.rotation.z = rotationRef.current.z;
    };

    canvas.addEventListener('mousedown', onMouseDown);
    canvas.addEventListener('mousemove', onMouseMove);
    canvas.addEventListener('mouseup', onMouseUp);
    canvas.addEventListener('mouseleave', onMouseUp);
    canvas.addEventListener('wheel', onWheel, { passive: false });

    return () => {
      canvas.removeEventListener('mousedown', onMouseDown);
      canvas.removeEventListener('mousemove', onMouseMove);
      canvas.removeEventListener('mouseup', onMouseUp);
      canvas.removeEventListener('mouseleave', onMouseUp);
      canvas.removeEventListener('wheel', onWheel);
    };
  };

  function frameObject(object, camera) {
    const box = new THREE.Box3().setFromObject(object);
    const size = box.getSize(new THREE.Vector3()).length();

    camera.near = size / 100;
    camera.far = size * 100;
    camera.updateProjectionMatrix();

    camera.position.set(0, size * 0.6, size * 1.2);
    camera.lookAt(0, 0, 0);

    console.log("📐 Model size:", size);
  }

  // // Create skeleton visualization from MHR joints
  // const createSamStyleSkeleton = (joints) => {
  //   if (!joints || joints.length === 0) {
  //     console.warn("❌ Invalid joints data:", joints?.length);
  //     return null;
  //   }

  //   const group = new THREE.Group();
  //   const numJoints = joints.length;
    
  //   console.log(`🦴 Creating skeleton with ${numJoints} joints`);

  //   const BONES = buildBones(MHR_PARENTS, numJoints);
  //   console.log(`🦴 Will create ${BONES.length} bones`);

  //   const isValidJoint = (joint) => {
  //     if (!joint || joint.length < 3) return false;
  //     const [x, y, z] = joint;
  //     return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) &&
  //            Math.abs(x) < 100 && Math.abs(y) < 100 && Math.abs(z) < 100;
  //   };

  //   joints.forEach((j, i) => {
  //     if (!isValidJoint(j)) {
  //       console.warn(`⚠️ Invalid joint at index ${i}:`, j);
  //     }
  //   });

  //   const boneMaterial = new THREE.MeshBasicMaterial({
  //     color: 0xdddddd,
  //     transparent: true,
  //     opacity: 0.9,
  //     depthTest: true,
  //   });

  //   const jointMaterials = {
  //     torso: new THREE.MeshBasicMaterial({ color: 0xff6b6b, depthTest: true }),
  //     arm: new THREE.MeshBasicMaterial({ color: 0x4ecdc4, depthTest: true }),
  //     leg: new THREE.MeshBasicMaterial({ color: 0x95e1d3, depthTest: true }),
  //     extremity: new THREE.MeshBasicMaterial({ color: 0xf38181, depthTest: true }),
  //     hand: new THREE.MeshBasicMaterial({ color: 0xffd93d, depthTest: true }),
  //     face: new THREE.MeshBasicMaterial({ color: 0xa8dadc, depthTest: true })
  //   };

  //   const BONE_RADIUS = 0.008;
  //   const JOINT_RADIUS_LARGE = 0.015;
  //   const JOINT_RADIUS_SMALL = 0.010;

  //   function createBone(startIdx, endIdx, start, end) {
  //     if (!isValidJoint(start) || !isValidJoint(end)) {
  //       return null;
  //     }

  //     const startVec = new THREE.Vector3(...start);
  //     const endVec = new THREE.Vector3(...end);

  //     const dir = new THREE.Vector3().subVectors(endVec, startVec);
  //     const length = dir.length();

  //     if (length < 1e-4 || length > 10) {
  //       return null;
  //     }

  //     const geometry = new THREE.CylinderGeometry(BONE_RADIUS, BONE_RADIUS, length, 8);
  //     const bone = new THREE.Mesh(geometry, boneMaterial);

  //     const mid = new THREE.Vector3().addVectors(startVec, endVec).multiplyScalar(0.5);
  //     bone.position.copy(mid);

  //     bone.quaternion.setFromUnitVectors(
  //       new THREE.Vector3(0, 1, 0),
  //       dir.normalize()
  //     );

  //     return bone;
  //   }

  //   let boneCount = 0;
  //   BONES.forEach(([parent, child]) => {
  //     if (parent < joints.length && child < joints.length) {
  //       const bone = createBone(parent, child, joints[parent], joints[child]);
  //       if (bone) {
  //         group.add(bone);
  //         boneCount++;
  //       }
  //     }
  //   });
  //   console.log(`📊 Created ${boneCount}/${BONES.length} bones`);

  //   function getJointMaterialAndSize(index) {
  //     if (index <= 13) return { material: jointMaterials.torso, radius: JOINT_RADIUS_LARGE };
      
  //     if (index >= 14 && index <= 21) {
  //       if (index === 20 || index === 21) {
  //         return { material: jointMaterials.extremity, radius: JOINT_RADIUS_SMALL };
  //       }
  //       return { material: jointMaterials.arm, radius: JOINT_RADIUS_LARGE };
  //     }
      
  //     if (index >= 22 && index <= 29) {
  //       return { material: jointMaterials.hand, radius: JOINT_RADIUS_SMALL };
  //     }
      
  //     if (index >= 30 && index <= 32) {
  //       return { material: jointMaterials.face, radius: JOINT_RADIUS_SMALL };
  //     }
      
  //     return { material: jointMaterials.torso, radius: JOINT_RADIUS_SMALL };
  //   }

  //   let jointCount = 0;
  //   joints.forEach((j, index) => {
  //     if (!isValidJoint(j)) return;
      
  //     const { material, radius } = getJointMaterialAndSize(index);
  //     const jointGeometry = new THREE.SphereGeometry(radius, 12, 12);
  //     const joint = new THREE.Mesh(jointGeometry, material);
  //     joint.position.set(j[0], j[1], j[2]);
  //     group.add(joint);
  //     jointCount++;
  //   });
  //   console.log(`📊 Created ${jointCount}/${numJoints} joints`);

  //   return group;
  // };

  const loadAllFrames = async (frameFiles) => {
    console.log(`📦 Loading ${frameFiles.length} frames...`);
    
    for (let i = 0; i < frameFiles.length; i++) {
      const frameFile = frameFiles[i];
      const url = `${API}/models/${selectedPerson}/${frameFile}`;
      
      try {
        const response = await fetch(url, {
          headers: {
            'ngrok-skip-browser-warning': 'true'
          }
        });

        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }

        const blob = await response.blob();
        console.log(`✅ Frame ${i + 1}/${frameFiles.length} loaded: ${blob.size} bytes`);

        const objectURL = URL.createObjectURL(blob);
        
        // Cache GLB blob URL to sessionStorage
        sessionStorage.setItem(`glb_file_${selectedPerson}_${i}`, objectURL);

        await new Promise((resolve, reject) => {
          loaderRef.current.load(
            objectURL,
            gltf => {
              const model = gltf.scene;

              model.traverse(obj => {
                if (obj.isMesh) {
                  obj.material.side = THREE.DoubleSide;
                  obj.material.transparent = true;
                  obj.material.opacity = 0.4;
                  obj.material.depthWrite = false;
                  obj.material.needsUpdate = true;
                }
              });

              modelsRef.current[i] = model;
              
              setLoadingProgress(Math.round(((i + 1) / frameFiles.length) * 100));
              
              resolve();
            },
            undefined,
            err => {
              console.error(`❌ Error loading frame ${i}:`, err);
              URL.revokeObjectURL(objectURL);
              reject(err);
            }
          );
        });
      } catch (err) {
        console.error(`❌ Fetch error for frame ${i}:`, err);
      }
    }
    
    // Cache frame images for Analysis screen
    console.log("📸 Caching frame images...");
    for (let i = 0; i < frameFiles.length; i++) {
      const frameFile = frameFiles[i];
      const frameImageName = frameFile.replace(".glb", ".jpg");
      const imageUrl = `${API}/frames/${frameImageName}`;
      
      try {
        const imgResponse = await fetch(imageUrl, {
          headers: {
            'ngrok-skip-browser-warning': 'true'
          }
        });
        
        if (imgResponse.ok) {
          const imgBlob = await imgResponse.blob();
          const blobUrl = URL.createObjectURL(imgBlob);
          // Store in sessionStorage as key-value pair
          sessionStorage.setItem(`frame_image_${selectedPerson}_${i}`, blobUrl);
          console.log(`✅ Cached frame image ${i + 1}/${frameFiles.length}`);
        }
      } catch (err) {
        console.error(`⚠️ Error caching frame image ${i}:`, err);
      }
    }
    
    console.log("✅ All frames, GLB files, and images cached!");
  };

  const displayFrame = (frameIndex) => {
    if (!sceneRef.current) return;
    
    const scene = sceneRef.current;
    
    const objectsToRemove = [];
    scene.traverse(obj => {
      if (obj.isMesh || (obj.type === 'Group' && obj.parent === scene)) {
        if (!obj.isGridHelper && !obj.isAxesHelper) {
          objectsToRemove.push(obj);
        }
      }
    });
    
    objectsToRemove.forEach(obj => {
      if (obj.parent === scene) {
        scene.remove(obj);
      }
    });

    const model = modelsRef.current[frameIndex];
    if (model) {
      const modelClone = model.clone();
      
      // Get model center for alignment
      const box = new THREE.Box3().setFromObject(modelClone);
      const center = box.getCenter(new THREE.Vector3());
      
      const wrapper = new THREE.Group();
      
      // Center the model at origin before rotation
      modelClone.position.set(-center.x, -center.y, -center.z);
      
      // Apply -135 degree rotation to the model to match its default orientation
      const modelWrapper = new THREE.Group();
      modelWrapper.add(modelClone);
      modelWrapper.rotation.x = -135 * (Math.PI / 180); // Convert to radians
      wrapper.add(modelWrapper);
      
      // // Add skeleton with proper coordinate processing
      // if (showSkeleton && jointsDataRef.current && jointsDataRef.current[frameIndex]) {
      //   const frameData = jointsDataRef.current[frameIndex];
      //   let joints = frameData.pred_joint_coords || frameData.mhr_joints || frameData.joints;
        
      //   if (joints && joints.length > 0) {
      //     // 1. Remove virtual root (first joint)
      //     if (joints.length > 1) {
      //       joints = joints.slice(1);
      //     }
          
      //     // 2. Recenter to pelvis (now index 0 after removing root)
      //     const pelvis = [...joints[0]];
      //     joints = joints.map(j => [
      //       j[0] - pelvis[0],
      //       j[1] - pelvis[1],
      //       j[2] - pelvis[2]
      //     ]);
          
      //     // 3. No Y-flip needed - the -135 degree rotation handles orientation
      //     // joints = joints.map(j => [j[0], -j[1], j[2]]);
          
      //     const skeleton = createSamStyleSkeleton(joints);

      //     if (skeleton) {
      //       // Apply same transformations as model
      //       const skeletonWrapper = new THREE.Group();
      //       skeletonWrapper.add(skeleton);
      //       skeletonWrapper.rotation.x = -135 * (Math.PI / 180); // Same rotation as model
      //       wrapper.add(skeletonWrapper);
      //       skeletonRef.current = skeletonWrapper;
      //     }
      //   }
      // }
      
      wrapper.rotation.x = rotationRef.current.x;
      wrapper.rotation.y = rotationRef.current.y;
      wrapper.rotation.z = rotationRef.current.z;
      
      scene.add(wrapper);
      currentModelRef.current = wrapper;
      
      frameObject(modelClone, cameraRef.current);
      
      // Clear and update overlay
      clearOverlay();
      if (showProjectionOverlay) {
        // EXAMPLE: Draw a projection of the model's bounding box
        // This demonstrates how to use the projection system
        const box = new THREE.Box3().setFromObject(modelClone);
        const minCorner = box.min.toArray();
        const maxCorner = box.max.toArray();
        drawBoundingBoxProjection(minCorner, maxCorner);
      }
      
      console.log(`🎯 Displaying frame ${frameIndex + 1} with rotation:`, rotationRef.current);
    } else {
      console.warn(`⚠️ Frame ${frameIndex} not found in cache`);
      clearOverlay();
    }
  };

  const isBodyInfoMissing = !heightCm || !weightKg;
  const canAnalyze = selectedShot && selectedHandedness && selectedView && !isBodyInfoMissing;

  return (
    <div style={{
      display: "flex",
      height: "100vh",
      background: "black",
      color: "#b7ff9a"
    }}>
      {/* LEFT PANEL */}
      <div style={{
        width: "20%",
        borderRight: "2px solid #1aff8c",
        padding: "20px",
        overflowY: "auto",
        display: "flex",
        flexDirection: "column",
        height: "100vh"
      }}>

        <h3>Detected Players</h3>

        <div style={{ marginTop: "10px", color: "#888" }}>
            Select the batsman to analyze.
          </div>

        {people.length === 0 && (
          <div style={{ marginTop: "20px", color: "#888" }}>
            No players detected yet. Upload a video to begin.
          </div>
        )}

        {people.map(person => (
          <div
            key={person}
            onClick={() => setSelectedPerson(person)}
            style={{
              padding: "14px",
              marginTop: "15px",
              border: selectedPerson === person ? "2px solid #b7ff9a" : "1px solid #333",
              cursor: "pointer",
              borderRadius: "8px",
              background: selectedPerson === person ? "#102d20" : "transparent"
            }}
          >
            {person.toUpperCase()}
          </div>
        ))}

        {/* {selectedPerson && (
          <div style={{
            marginTop: "30px",
            padding: "15px",
            borderTop: "1px solid #333"
          }}>
            <label style={{
              display: "flex",
              alignItems: "center",
              cursor: "pointer",
              gap: "10px"
            }}>
              <input
                type="checkbox"
                checked={showSkeleton}
                onChange={(e) => setShowSkeleton(e.target.checked)}
                style={{
                  width: "18px",
                  height: "18px",
                  cursor: "pointer"
                }}
              />
              <span style={{ fontSize: "14px" }}>Show Skeleton</span>
            </label>
          </div>
        )} */}

        
        {selectedPerson && (
          <div style={{ display: "flex", flexDirection: "column", gap: "12px", marginTop: "auto" }}>
            {isBodyInfoMissing && (
          <div style={{
            background: "rgba(255, 107, 107, 0.15)",
            border: "1px solid #ff6b6b",
            borderRadius: "6px",
            padding: "10px",
            fontSize: "13px",
            color: "#ffb3b3"
          }}>
            ⚠️ Please enter <strong>height</strong> and <strong>weight</strong> before analysis.
          </div>
        )}
            {/* Height & Weight Inputs */}
<div style={{
  display: "grid",
  gridTemplateColumns: "1fr 1fr",
  gap: "10px"
}}>
  <input
    type="number"
    placeholder="Height (cm)"
    value={heightCm}
    onChange={(e) => setHeightCm(e.target.value)}
    min="120"
    max="230"
    style={{
      padding: "12px",
      background: "#2a2a2a",
      color: "#ffffff",
      border: "1px solid #444",
      borderRadius: "6px",
      fontSize: "14px",
      width: "100%"
    }}
  />

  <input
    type="number"
    placeholder="Weight (kg)"
    value={weightKg}
    onChange={(e) => setWeightKg(e.target.value)}
    min="30"
    max="150"
    style={{
      padding: "12px",
      background: "#2a2a2a",
      color: "#ffffff",
      border: "1px solid #444",
      borderRadius: "6px",
      fontSize: "14px",
      width: "100%"
    }}
  />
</div>

            <label style={{
              display: "flex",
              alignItems: "center",
              cursor: "pointer",
              gap: "10px",
              padding: "12px",
              background: "#2a2a2a",
              borderRadius: "6px",
              border: "1px solid #444"
            }}>
              <input
                type="checkbox"
                checked={showProjectionOverlay}
                onChange={(e) => setShowProjectionOverlay(e.target.checked)}
                style={{
                  width: "18px",
                  height: "18px",
                  cursor: "pointer"
                }}
              />
              <span style={{ fontSize: "14px" }}>Show 3D Projection Overlay</span>
            </label>

            <select
              value={selectedHandedness}
              onChange={(e) => setSelectedHandedness(e.target.value)}
              style={{
                padding: "12px",
                background: "#2a2a2a",
                color: "#ffffff",
                border: "1px solid #444",
                borderRadius: "6px",
                fontSize: "14px",
                cursor: "pointer",
                width: "100%",
                fontWeight: "500"
              }}
            >
              <option value="">Select batsman handedness</option>
              <option value="Right">Right Handed</option>
              <option value="Left">Left Handed</option>
            </select>

            <select
              value={selectedShot}
              onChange={(e) => setSelectedShot(e.target.value)}
              style={{
                padding: "12px",
                background: "#2a2a2a",
                color: "#ffffff",
                border: "1px solid #444",
                borderRadius: "6px",
                fontSize: "14px",
                cursor: "pointer",
                width: "100%",
                fontWeight: "500"
              }}
            >
              <option value="">Select shot to analyze</option>
              <option value="Straight Drive">Straight Drive</option>
              <option value="Cover Drive">Cover Drive</option>
              <option value="Lofted Drive">Lofted Drive</option>
              <option value="Inside Out">Inside Out</option>
              <option value="Off Drive">Off Drive</option>
              <option value="On Drive">On Drive</option>
              <option value="Flick">Flick</option>
              <option value="Leg Glance">Leg Glance</option>
              <option value="Heave">Heave</option>
              <option value="Square Cut">Square Cut</option>
              <option value="Late Cut">Late Cut</option>
              <option value="Upper Cut">Upper Cut</option>
              <option value="Pull/Hook">Pull/Hook</option>
              <option value="Sweep">Sweep</option>
              <option value="Slog Sweep">Slog Sweep</option>
              <option value="Paddle Sweep">Paddle Sweep</option>
              <option value="Reverse Sweep">Reverse Sweep</option>
              <option value="Switch Hit">Switch Hit</option>
              <option value="Scoop">Scoop</option>
              <option value="Helicopter Shot">Helicopter Shot</option>
              <option value="Leave">Leave</option>
              <option value="Duck">Duck</option>
              <option value="Front Foot Defence">Front Foot Defence</option>
              <option value="Back Foot Defence">Back Foot Defence</option>
            </select>

            <select
              value={selectedView}
              onChange={(e) => setSelectedView(e.target.value)}
              style={{
                padding: "12px",
                background: "#2a2a2a",
                color: "#ffffff",
                border: "1px solid #444",
                borderRadius: "6px",
                fontSize: "14px",
                cursor: "pointer",
                width: "100%",
                fontWeight: "500"
              }}
            >
              <option value="">Select camera view</option>
              <option value="Side">Side View</option>
              <option value="Front">Front View</option>
            </select>
            <button
  onClick={() => {
    if (!canAnalyze) return;
    navigate('/analysis', {
      state: {
        person: selectedPerson,
        shot: selectedShot,
        handedness: selectedHandedness,
        view: selectedView,
        heightCm,
        weightKg
      }
    });
  }}
  disabled={!canAnalyze}
  style={{
    padding: "16px 24px",
    background: !canAnalyze
      ? "#666666"
      : "linear-gradient(135deg, #1aff8c, #b7ff9a)",
    color: !canAnalyze ? "#999999" : "black",
    border: "none",
    borderRadius: "8px",
    fontSize: "16px",
    fontWeight: "600",
    cursor: !canAnalyze ? "not-allowed" : "pointer",
    width: "100%",
    transition: "transform 0.2s, box-shadow 0.2s",
    opacity: !canAnalyze ? 0.6 : 1
  }}
  onMouseEnter={(e) => {
    if (!canAnalyze) return;
    e.target.style.transform = "translateY(-2px)";
    e.target.style.boxShadow = "0 4px 12px rgba(26, 255, 140, 0.4)";
  }}
  onMouseLeave={(e) => {
    if (!canAnalyze) return;
    e.target.style.transform = "translateY(0)";
    e.target.style.boxShadow = "none";
  }}
>
  {!selectedShot
    ? "Select a shot to analyze"
      : !selectedHandedness
        ? "Select batsman handedness"
        : !selectedView
        ? "Select camera view"
        : isBodyInfoMissing
        ? "Enter height & weight"
        : `Analyze ${selectedPerson.toUpperCase()}`}
</button>

          </div>
        )}
      </div>

      {/* CENTER — 3D VIEWER */}
      <div style={{
        width: "80%",
        display: "flex",
        flexDirection: "column",
        position: "relative"
      }}>
        {isLoadingFrames && (
          <div style={{
            position: "absolute",
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: "rgba(0, 0, 0, 0.8)",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 10
          }}>
            <div style={{ fontSize: "24px", marginBottom: "20px" }}>
              Loading Frames...
            </div>
            <div style={{ 
              width: "300px", 
              height: "30px", 
              background: "#333", 
              borderRadius: "15px",
              overflow: "hidden"
            }}>
              <div style={{
                width: `${loadingProgress}%`,
                height: "100%",
                background: "linear-gradient(90deg, #1aff8c, #b7ff9a)",
                transition: "width 0.3s ease"
              }} />
            </div>
            <div style={{ marginTop: "10px", fontSize: "18px" }}>
              {loadingProgress}%
            </div>
          </div>
        )}

        <div ref={mountRef} style={{ 
          flex: 1, 
          background: "#1a1a1a",
          width: "100%",
          height: "100%",
          cursor: isDraggingRef.current ? 'grabbing' : 'grab'
        }} />

        {/* TIMELINE */}
        <div style={{
          height: "80px",
          background: "#111",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: "0 30px",
          flexShrink: 0,
          borderTop: "1px solid #333"
        }}>
          {frames.length > 0 && !isLoadingFrames ? (
            <div style={{ 
              width: "100%", 
              display: "flex", 
              alignItems: "center", 
              gap: "20px" 
            }}>
              <input
                type="range"
                min="0"
                max={frames.length - 1}
                value={currentFrame}
                onChange={e => setCurrentFrame(parseInt(e.target.value))}
                style={{ 
                  flex: 1,
                  height: "8px",
                  cursor: "pointer"
                }}
              />
              <span style={{ 
                minWidth: "120px", 
                textAlign: "center",
                fontSize: "16px",
                fontWeight: "500"
              }}>
                Frame {currentFrame + 1} / {frames.length}
              </span>
            </div>
          ) : (
            <span style={{ color: "#888" }}>
              {selectedPerson ? "Loading frames..." : "Select a player to view frames"}
            </span>
          )}
          <div style={{
            position: "absolute",
            bottom: "90px",
            right: "20px",
            background: "rgba(0, 0, 0, 0.7)",
            padding: "10px 15px",
            borderRadius: "8px",
            fontSize: "12px",
            color: "#888" 
          }}>
            <div>🖱️ <strong>Drag:</strong> Rotate X/Y</div>
            <div>🖱️ <strong>Scroll:</strong> Rotate Z</div>
          </div>
        </div>
      </div>
    </div>
  );
}
