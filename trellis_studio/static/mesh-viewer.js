import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

export async function showMesh(container, url, options = {}) {
  container.replaceChildren();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#101721');
  const renderer = new THREE.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(container.clientWidth, container.clientHeight);
  container.append(renderer.domElement);

  const camera = new THREE.PerspectiveCamera(38, container.clientWidth / container.clientHeight, .01, 100);
  camera.position.set(1.3, .8, 1.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x829aab, 2.5));
  const light = new THREE.DirectionalLight(0xffffff, 3);
  light.position.set(2, 4, 3);
  scene.add(light);

  const gltf = await new GLTFLoader().loadAsync(url);
  scene.add(gltf.scene);
  const box = new THREE.Box3().setFromObject(gltf.scene);
  controls.target.copy(box.getCenter(new THREE.Vector3()));
  const grid = new THREE.GridHelper(3, 24, 0x31433e, 0x24312d);
  grid.position.y = box.min.y - .01;
  scene.add(grid);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const brushLayer = new THREE.Group();
  scene.add(brushLayer);
  const brushMaterial = new THREE.MeshBasicMaterial({color: 0xffc43d, transparent: true, opacity: .72});
  const brushGeometry = new THREE.SphereGeometry(1, 10, 8);
  const brushPoints = [];
  let brushEnabled = false;
  let brushRadius = .06;
  let isPainting = false;
  let lastPaintTime = 0;
  let stopped = false;
  let wireframe = false;

  function showBrushPoint(point) {
    const marker = new THREE.Mesh(brushGeometry, brushMaterial);
    marker.position.copy(point);
    marker.scale.setScalar(brushRadius * .28);
    brushLayer.add(marker);
    brushPoints.push(point.clone());
    options.onBrushPoint?.(point.clone());
  }

  function paintAt(event, force = false) {
    const now = performance.now();
    if (!force && now - lastPaintTime < 45) return;
    lastPaintTime = now;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1,
                -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const meshes = [];
    gltf.scene.traverse(item => { if (item.isMesh) meshes.push(item); });
    const hit = raycaster.intersectObjects(meshes, false)[0];
    if (hit) showBrushPoint(hit.point);
  }

  function pointerDown(event) {
    if (!brushEnabled || event.button !== 0) return;
    event.preventDefault();
    controls.enabled = false;
    isPainting = true;
    renderer.domElement.setPointerCapture(event.pointerId);
    paintAt(event, true);
  }

  function pointerMove(event) {
    if (brushEnabled && isPainting) paintAt(event);
  }

  function pointerUp() {
    isPainting = false;
    if (brushEnabled) controls.enabled = false;
  }

  renderer.domElement.addEventListener('pointerdown', pointerDown);
  renderer.domElement.addEventListener('pointermove', pointerMove);
  renderer.domElement.addEventListener('pointerup', pointerUp);
  renderer.domElement.addEventListener('pointercancel', pointerUp);

  function frame() {
    if (stopped) return;
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  frame();

  const observer = new ResizeObserver(() => {
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  });
  observer.observe(container);

  return {
    toggleWireframe() {
      wireframe = !wireframe;
      gltf.scene.traverse(item => {
        if (!item.isMesh) return;
        const materials = Array.isArray(item.material) ? item.material : [item.material];
        materials.forEach(material => { material.wireframe = wireframe; });
      });
    },
    setBrushEnabled(enabled) {
      brushEnabled = enabled;
      controls.enabled = !enabled;
      renderer.domElement.style.cursor = enabled ? 'crosshair' : 'grab';
    },
    setBrushRadius(radius) {
      brushRadius = radius;
      for (const marker of brushLayer.children) marker.scale.setScalar(radius * .28);
    },
    setBrushPoints(points, radius) {
      brushPoints.length = 0;
      brushLayer.clear();
      brushRadius = radius;
      for (const point of points) {
        const marker = new THREE.Mesh(brushGeometry, brushMaterial);
        marker.position.fromArray(point);
        marker.scale.setScalar(radius * .28);
        brushLayer.add(marker);
        brushPoints.push(new THREE.Vector3(...point));
      }
    },
    getBrushPointsWorld() {
      return brushPoints.map(point => point.toArray());
    },
    dispose() {
      stopped = true;
      observer.disconnect();
      controls.dispose();
      renderer.domElement.removeEventListener('pointerdown', pointerDown);
      renderer.domElement.removeEventListener('pointermove', pointerMove);
      renderer.domElement.removeEventListener('pointerup', pointerUp);
      renderer.domElement.removeEventListener('pointercancel', pointerUp);
      brushGeometry.dispose();
      brushMaterial.dispose();
      scene.traverse(item => {
        item.geometry?.dispose();
        if (!item.material) return;
        const materials = Array.isArray(item.material) ? item.material : [item.material];
        materials.forEach(material => {
          material.map?.dispose();
          material.normalMap?.dispose();
          material.roughnessMap?.dispose();
          material.metalnessMap?.dispose();
          material.dispose();
        });
      });
      renderer.dispose();
      container.replaceChildren();
    }
  };
}
