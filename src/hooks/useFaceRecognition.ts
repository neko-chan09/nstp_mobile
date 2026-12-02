import {Platform} from 'react-native';
import {alignedFaceCrop,assessPreviewGuide,uprightDetection} from '../ml/facePipeline';
import {RegistrationHold} from '../ml/registrationHold';
import {RegistrationSamples} from '../ml/registrationSamples';
// src/hooks/useFaceRecognition.ts
import { useCallback, useEffect, useRef, useState } from "react";
import { scheduleOnRN } from "react-native-worklets";
import { useSharedValue } from "react-native-reanimated";
import { useCameraDevice, useFrameOutput } from "react-native-vision-camera";
import {
  useFaceDetector,
  type FaceDetectorOptions,
} from "react-native-vision-camera-face-detector";
import { useResizer } from "react-native-vision-camera-resizer";

import {
  preprocess,
  embedFace,
  FACE_EMBEDDING_CONFIG,
} from "../ml/faceEmbedding";
import { FaceLiveness, captureQuality, consistentEmbedding, type FaceObservation } from "../ml/faceLiveness";
import type { FacePose } from "../types/face";

type Mode = "register" | "recognize";

export interface UseFaceRecognitionOptions {
  mode: Mode;
  captureOwner?: string | number;
  previewSize?: {width:number;height:number};
  /** Called when a pose embedding is ready (register mode) */
  onCaptured?: (embedding: Float32Array) => void;
  /** Called when a live embedding is ready (recognize mode) */
  onEmbedding?: (embedding: Float32Array) => void;
  /** Called when no face was found */
  onNoFaceFound?: () => void;
  minIntervalMs?: number;
  autoScan?: boolean;
  /** Register mode: which pose to capture right now */
  targetPose?: FacePose | null;
  onPoseChange?: (pose: FacePose | "none") => void;
  /**
   * NEW: When true (default), the face must be centered inside the
   * oval guide before a capture is triggered. Set false to disable
   * (e.g. for background check-in where the user can't see the oval).
   */
  requireFaceInOval?: boolean;
  /** NEW: How long (ms) the face must stay inside the oval before capture. */
  ovalDwellMs?: number;
  /** NEW: Called when the face moves in/out of the oval (optional). */
  onOvalStateChange?: (inside: boolean) => void;
}

const FACE_DETECTION_OPTIONS: FaceDetectorOptions = {
  performanceMode: "accurate",
  runLandmarks: true,
  runContours: false,
  runClassifications: true,
  minFaceSize: 0.35,
  trackingEnabled: true,
};

const DETECTOR_COORDINATES_ARE_RAW = Platform.OS === 'ios';
const RESIZE_WIDTH = 320;
const RESIZE_HEIGHT = 240;

const OVAL_DWELL_MS = 300; // default face-in-oval dwell

// ---------- Oval geometry (in RESIZED frame coords) ----------
// The UI oval is 260x320 centered on screen. When we resize the frame
// to 320x240 with `scaleMode: "contain"`, the oval in screen space
// maps to the center of the resized frame. We use a generous region
// so small head movements don't cancel a capture.
const OVAL_CX = RESIZE_WIDTH / 2; // 160
const OVAL_CY = RESIZE_HEIGHT / 2; // 120
// Radius chosen to fit the on-screen oval after `contain` scaling.
// Wider than tall to match the 260x320 â†’ 320x240 contain fit.
const OVAL_RX = RESIZE_WIDTH * 0.38; // â‰ˆ 121.6
const OVAL_RY = RESIZE_HEIGHT * 0.42; // â‰ˆ 100.8
// The face's *center* must be within this fraction of the oval radius.
// 1.0 = touch the edge, 0.85 = must be comfortably inside.
const OVAL_CENTER_TOLERANCE = 0.85;
// Minimum face size relative to the oval's short axis so we ignore
// tiny background faces.
const MIN_FACE_SIZE_RATIO = 0.35;

const FRONT_YAW_RANGE: [number, number] = [-15, 15];
const LEFT_YAW_RANGE: [number, number] = [25, 60];
const RIGHT_YAW_RANGE: [number, number] = [-60, -25];

const BUSY_WATCHDOG_MS = 5000;

function getYawAngle(face: { yawAngle?: number; angleY?: number }): number {
  "worklet";
  return face.yawAngle ?? face.angleY ?? 0;
}

function classifyPose(yawDeg: number): FacePose | "none" {
  "worklet";
  if (yawDeg >= FRONT_YAW_RANGE[0] && yawDeg <= FRONT_YAW_RANGE[1]) {
    return "front";
  }
  if (yawDeg >= LEFT_YAW_RANGE[0] && yawDeg <= LEFT_YAW_RANGE[1]) {
    return "left";
  }
  if (yawDeg >= RIGHT_YAW_RANGE[0] && yawDeg <= RIGHT_YAW_RANGE[1]) {
    return "right";
  }
  return "none";
}

/**
 * Returns true if the face's bounding box (given in DETECTOR coords)
 * is centered inside the oval region once scaled to the resized frame.
 */
function isFaceInsideOval(
  box: { x: number; y: number; width: number; height: number },
  scaleX: number,
  scaleY: number,
): boolean {
  "worklet";

  // Face center in resized-frame coords
  const cx = (box.x + box.width / 2) * scaleX;
  const cy = (box.y + box.height / 2) * scaleY;
  const fw = box.width * scaleX;
  const fh = box.height * scaleY;

  // --- Size gate: ignore tiny faces far in the background ---
  const faceShortSide = Math.min(fw, fh);
  const ovalShortSide = Math.min(OVAL_RX, OVAL_RY) * 2;
  if (faceShortSide < ovalShortSide * MIN_FACE_SIZE_RATIO) {
    return false;
  }

  // --- Center gate: face center must be inside the oval ---
  const dx = (cx - OVAL_CX) / (OVAL_RX * OVAL_CENTER_TOLERANCE);
  const dy = (cy - OVAL_CY) / (OVAL_RY * OVAL_CENTER_TOLERANCE);
  const distSq = dx * dx + dy * dy;

  return distSq <= 1.0;
}

const B64_CHARS =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

function uint8ToBase64(bytes: Uint8Array): string {
  "worklet";
  let result = "";
  const len = bytes.length;
  for (let i = 0; i < len; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < len ? bytes[i + 1] : 0;
    const b2 = i + 2 < len ? bytes[i + 2] : 0;
    const triple = (b0 << 16) | (b1 << 8) | b2;
    result += B64_CHARS[(triple >> 18) & 0x3f];
    result += B64_CHARS[(triple >> 12) & 0x3f];
    result += i + 1 < len ? B64_CHARS[(triple >> 6) & 0x3f] : "=";
    result += i + 2 < len ? B64_CHARS[triple & 0x3f] : "=";
  }
  return result;
}

const BASE64_LOOKUP = (() => {
  const lookup = new Uint8Array(256);
  for (let i = 0; i < B64_CHARS.length; i++) {
    lookup[B64_CHARS.charCodeAt(i)] = i;
  }
  return lookup;
})();

function base64ToUint8(base64: string): Uint8Array {
  let bufferLength = base64.length * 0.75;
  if (base64.endsWith("==")) bufferLength -= 2;
  else if (base64.endsWith("=")) bufferLength -= 1;

  const bytes = new Uint8Array(bufferLength);
  let p = 0;
  for (let i = 0; i < base64.length; i += 4) {
    const e1 = BASE64_LOOKUP[base64.charCodeAt(i)];
    const e2 = BASE64_LOOKUP[base64.charCodeAt(i + 1)];
    const e3 = BASE64_LOOKUP[base64.charCodeAt(i + 2)];
    const e4 = BASE64_LOOKUP[base64.charCodeAt(i + 3)];

    bytes[p++] = (e1 << 2) | (e2 >> 4);
    if (base64[i + 2] !== "=") bytes[p++] = ((e2 & 15) << 4) | (e3 >> 2);
    if (base64[i + 3] !== "=") bytes[p++] = ((e3 & 3) << 6) | e4;
  }
  return bytes;
}

function cropFaceToUint8(
  fullBuffer: Uint8Array,
  box: { x: number; y: number; width: number; height: number },
  scaleX: number,
  scaleY: number,
  outSize: number,
): Uint8Array {
  "worklet";
  const out = new Uint8Array(outSize * outSize * 3);

  const bx = box.x * scaleX;
  const by = box.y * scaleY;
  const bw = box.width * scaleX;
  const bh = box.height * scaleY;

  const cx = bx + bw / 2;
  const cy = by + bh / 2;
  const side = Math.max(bw, bh) * 1.35;

  const halfSide = side / 2;
  const srcX0 = cx - halfSide;
  const srcY0 = cy - halfSide;

  for (let oy = 0; oy < outSize; oy++) {
    const sy = Math.min(
      RESIZE_HEIGHT - 1,
      Math.max(0, Math.floor(srcY0 + (oy / outSize) * side)),
    );
    for (let ox = 0; ox < outSize; ox++) {
      const sx = Math.min(
        RESIZE_WIDTH - 1,
        Math.max(0, Math.floor(srcX0 + (ox / outSize) * side)),
      );
      const srcIdx = (sy * RESIZE_WIDTH + sx) * 3;
      const dstIdx = (oy * outSize + ox) * 3;
      out[dstIdx] = fullBuffer[srcIdx];
      out[dstIdx + 1] = fullBuffer[srcIdx + 1];
      out[dstIdx + 2] = fullBuffer[srcIdx + 2];
    }
  }
  return out;
}

export function useFaceRecognition({
  mode,
  captureOwner,
  previewSize,
  onCaptured,
  onEmbedding,
  onNoFaceFound,
  minIntervalMs = 250,
  autoScan = true,
  targetPose = null,
  onPoseChange,
  requireFaceInOval = true,
  ovalDwellMs = OVAL_DWELL_MS,
  onOvalStateChange,
}: UseFaceRecognitionOptions) {
  const measuredPreview = useSharedValue({width:0,height:0});
  useEffect(() => { measuredPreview.value = previewSize ?? {width:0,height:0}; }, [previewSize?.width,previewSize?.height,measuredPreview]);
  const ownerRef = useRef(captureOwner); ownerRef.current=captureOwner;
  const liveRef = useRef(new FaceLiveness(mode));
  const registrationHold = useRef(new RegistrationHold());
  const registrationSamples = useRef(new RegistrationSamples());
  const registrationScope = useRef('');
  const captureRequested = useSharedValue(false);
  const captureScope = useSharedValue('');
  const samplesRef = useRef<Float32Array[]>([]);
  const liveAllowed = useSharedValue(false);
  const [livenessPrompt, setLivenessPrompt] = useState(liveRef.current.prompt);
  const captureHintRef=useRef({message:'',until:0});
  function captureHint(message:string,duration=1400){captureHintRef.current={message,until:Date.now()+duration};setLivenessPrompt(message);}
  const handleObservation = useCallback((observation: FaceObservation) => {
    const live = liveRef.current.observe(observation);
    if(mode==='register'){
      const epoch=registrationHold.current.epoch;
      const hold=registrationHold.current.observe(observation,targetPose);
      const scope=JSON.stringify([ownerRef.current,targetPose,registrationHold.current.epoch]);
      if(scope!==registrationScope.current){registrationScope.current=scope;registrationSamples.current.reset(scope);captureScope.value=scope;captureRequested.value=false;}
      liveAllowed.value=live&&hold.sampling;
      if(!hold.sampling||epoch!==registrationHold.current.epoch)samplesRef.current=[];
      setLivenessPrompt(hold.sampling&&observation.centered&&captureHintRef.current.until>observation.at?captureHintRef.current.message:hold.prompt);
      if(live&&hold.ready&&registrationHold.current.permits(observation.trackingId,observation.at,true)){
        const completed=registrationSamples.current.take(scope,registrationHold.current.elapsed(observation.at),observation.at);
        if(completed){completeRegistration(completed);return;}
      }
      if(live&&hold.sampling&&registrationSamples.current.begin(scope,registrationHold.current.elapsed(observation.at),observation.at))captureRequested.value=true;
      return;
    }
    liveAllowed.value = live;
    if (liveRef.current.step === 'center') samplesRef.current = [];
    setLivenessPrompt(observation.centered&&captureHintRef.current.until>observation.at?captureHintRef.current.message:liveRef.current.prompt);
  }, [liveAllowed, mode, targetPose]);
  useEffect(() => {
    registrationHold.current.reset();
    registrationScope.current='';registrationSamples.current.reset('');captureRequested.value=false;
    captureHintRef.current={message:'',until:0};
    liveRef.current = new FaceLiveness(mode); samplesRef.current = []; liveAllowed.value = false;
    setLivenessPrompt(liveRef.current.prompt);
  }, [autoScan, targetPose, mode, liveAllowed, captureOwner]);
  const device = useCameraDevice("front");
  const faceDetector = useFaceDetector(FACE_DETECTION_OPTIONS);

  const { resizer } = useResizer({
    width: RESIZE_WIDTH,
    height: RESIZE_HEIGHT,
    channelOrder: "rgb",
    dataType: "uint8",
    pixelLayout: "interleaved",
    scaleMode: "contain",
  });

  // Sync refs to keep the worklet closure stable across renders
  const onCapturedRef = useRef(onCaptured);
  const onEmbeddingRef = useRef(onEmbedding);
  const onNoFaceFoundRef = useRef(onNoFaceFound);
  const onPoseChangeRef = useRef(onPoseChange);
  const onOvalStateChangeRef = useRef(onOvalStateChange);
  const modeRef = useRef(mode);
  const requireOvalRef = useRef(requireFaceInOval);
  const ovalDwellRef = useRef(ovalDwellMs);

  useEffect(() => {
    onCapturedRef.current = onCaptured;
    onEmbeddingRef.current = onEmbedding;
    onNoFaceFoundRef.current = onNoFaceFound;
    onPoseChangeRef.current = onPoseChange;
    onOvalStateChangeRef.current = onOvalStateChange;
    modeRef.current = mode;
    requireOvalRef.current = requireFaceInOval;
    ovalDwellRef.current = ovalDwellMs;
  }, [
    onCaptured,
    onEmbedding,
    onNoFaceFound,
    onPoseChange,
    onOvalStateChange,
    mode,
    requireFaceInOval,
    ovalDwellMs,
  ]);

  const lastRunRef = useRef(0);
  const isBusy = useSharedValue(false);

  // Watchdog: if `isBusy` gets stuck `true` for > BUSY_WATCHDOG_MS, reset it.
  const busySinceRef = useRef(0);

  const lastTargetPoseRef = useRef<FacePose | null>(null);
  const lastDetectedPoseRef = useRef<FacePose | "none">("none");
  const poseHoldStartRef = useRef(0);

  // --- Oval gating state ---
  const ovalInsideRef = useRef(false); // is the face currently inside the oval?
  const ovalHoldStartRef = useRef(0); // when did it first enter?

  const [isScanning, setIsScanning] = useState(false);

  function completeRegistration(embedding:Float32Array){
    captureRequested.value=false;liveAllowed.value=false;
    liveRef.current=new FaceLiveness(mode);samplesRef.current=[];
    setIsScanning(false);
    onCapturedRef.current?.(embedding);
  }

  const handleRegistrationCropFailure = useCallback((scope:string)=>{
    registrationSamples.current.fail(scope);
    if(scope!==registrationScope.current)return;
    captureRequested.value=false;
    setLivenessPrompt('Keep your whole face visible and hold still');
  },[captureRequested]);

  const handleEmbedding = useCallback(
    async (faceCropB64: string, trackingId?: number, scope?:string, capturedAt=Date.now()) => {
      const captureOwnerAtStart=ownerRef.current;
      const registrationEpoch=registrationHold.current.epoch;
      const registering=modeRef.current === "register";
      try {
        if(registering&&scope!==registrationScope.current)return;
        if (typeof faceCropB64 !== "string" || faceCropB64.length === 0) {
          throw new Error(`[UFR] invalid payload`);
        }
        const faceCrop = base64ToUint8(faceCropB64);
        if (faceCrop.length !== FACE_EMBEDDING_CONFIG.inputSize ** 2 * 3) {
          throw new Error(
            `[UFR] decoded crop wrong size: ${faceCrop.length}`,
          );
        }
        if (!liveRef.current.permits(trackingId, Date.now())) return;
        if (!captureQuality(faceCrop)) { samplesRef.current = []; if(!registering)liveAllowed.value=false;captureHint('Move to even lighting and keep your face clear'); return; }
        if(registering&&!registrationHold.current.permits(trackingId,Date.now()))return;
        const input = preprocess(faceCrop);
        const captureGate = liveRef.current;
        const sample = await embedFace(input);
        if(captureGate !== liveRef.current || ownerRef.current!==captureOwnerAtStart)return;
        if (!liveRef.current.permits(trackingId, Date.now())) return;
        if(registering&&(registrationEpoch!==registrationHold.current.epoch||!registrationHold.current.permits(trackingId,Date.now())))return;
        captureHintRef.current={message:'',until:0};
        if(registering){
          if(scope!==registrationScope.current)return;
          registrationSamples.current.add(scope!,sample,capturedAt);
          if(registrationHold.current.permits(trackingId,Date.now(),true)){
            const completed=registrationSamples.current.take(scope!,registrationHold.current.elapsed(Date.now()),Date.now());
            if(completed)completeRegistration(completed);
          }
          return;
        }
        // Attendance also requires three consistent captures after the blink.
        const embedding = consistentEmbedding(samplesRef.current, sample);
        if (!embedding) { setLivenessPrompt('Hold still. Checking several face captures…'); return; }
        liveRef.current = new FaceLiveness(mode); samplesRef.current = []; liveAllowed.value = false;
        setLivenessPrompt(liveRef.current.prompt);

        onEmbeddingRef.current?.(embedding);
      } catch (err) {
        if(registering)registrationHold.current.reset();
        liveRef.current = new FaceLiveness(mode); samplesRef.current = []; liveAllowed.value = false;
        captureHint('Keep the same face still. Improve the lighting and try this scan again.',1800);
        console.error("[UFR] embedding pipeline FAILED:", err);
      } finally {
        if(registering&&scope)registrationSamples.current.fail(scope);
        isBusy.value = false;
        busySinceRef.current = 0;
        setIsScanning(false);
        // Reset oval state so the next capture starts fresh
        if(!registering){
          ovalInsideRef.current = false;
          ovalHoldStartRef.current = 0;
          scheduleOnRN(handleOvalChange, false);
        }
      }
    },
    [isBusy, mode, liveAllowed],
  );

  const handleNoFaceFound = useCallback(() => {
    setIsScanning(false);
    onNoFaceFoundRef.current?.();
  }, []);

  const handlePoseChange = useCallback((pose: FacePose | "none") => {
    onPoseChangeRef.current?.(pose);
  }, []);

  const handleOvalChange = useCallback((inside: boolean) => {
    onOvalStateChangeRef.current?.(inside);
  }, []);

  const frameOutput = useFrameOutput({
    pixelFormat: "yuv",
    dropFramesWhileBusy: true,
    targetResolution: { width: RESIZE_WIDTH, height: RESIZE_HEIGHT },
    onFrame(frame) {
      "worklet";
      try {
        if (resizer == null || !autoScan) return;

        // Registration keeps observing the face while asynchronous inference runs.
        // No second inference is dispatched until the first one releases the lock.
        if (isBusy.value && targetPose == null) return;

        // ---------- REGISTER MODE with target pose ----------
        if (targetPose != null) {
          if (lastTargetPoseRef.current !== targetPose) {
            lastTargetPoseRef.current = targetPose;
            poseHoldStartRef.current = 0;
            lastDetectedPoseRef.current = "none";
            ovalHoldStartRef.current = 0;
            ovalInsideRef.current = false;
          }

          const now = Date.now();
          if (now - lastRunRef.current < Math.min(minIntervalMs, 80)) return;
          lastRunRef.current = now;

          const faces = faceDetector.detectFaces(frame);
          if (faces.length !== 1) {
            liveAllowed.value = false;
            scheduleOnRN(handleObservation, { count: faces.length, yaw: 0, centered: false, at: now });
            poseHoldStartRef.current = 0;
            ovalHoldStartRef.current = 0;
            if (lastDetectedPoseRef.current !== "none") {
              lastDetectedPoseRef.current = "none";
              scheduleOnRN(handlePoseChange, "none");
            }
            if (ovalInsideRef.current) {
              ovalInsideRef.current = false;
              scheduleOnRN(handleOvalChange, false);
            }
            return;
          }

          const face = faces.reduce((a, b) =>
            a.bounds.width * a.bounds.height > b.bounds.width * b.bounds.height
              ? a
              : b,
          );

          const geometry=uprightDetection(face.bounds,face.landmarks,face.frameWidth,face.frameHeight,frame.orientation,DETECTOR_COORDINATES_ARE_RAW);
          const faceWidth=geometry.width,faceHeight=geometry.height;
          const guidance=assessPreviewGuide(geometry.box,faceWidth,faceHeight,measuredPreview.value.width,measuredPreview.value.height);
          if(guidance.inside!==ovalInsideRef.current){ovalInsideRef.current=guidance.inside;scheduleOnRN(handleOvalChange,guidance.inside);}
          scheduleOnRN(handleObservation, { count: faces.length, trackingId: face.trackingId, yaw: getYawAngle(face), leftEye: face.leftEyeOpenProbability, rightEye: face.rightEyeOpenProbability, centered: guidance.inside, guidance: guidance.message, at: now });
          const detected = classifyPose(getYawAngle(face));
          if(detected!==lastDetectedPoseRef.current){lastDetectedPoseRef.current=detected;scheduleOnRN(handlePoseChange,detected);}
          // RegistrationHold is the single framing/pose timer. Avoid stacked dwell delays.
          if(!liveAllowed.value||isBusy.value||!captureRequested.value||!guidance.inside||detected!==targetPose)return;
          const requestScope=captureScope.value;
          captureRequested.value=false;
          let resized: any = null;
          try {
            resized = resizer.resize(frame);
            const fullBuffer = new Uint8Array(resized.getPixelBuffer());
            const faceCrop = alignedFaceCrop(fullBuffer,geometry.box,faceWidth,faceHeight,frame.orientation,frame.isMirrored,geometry.eyes,DETECTOR_COORDINATES_ARE_RAW?'ios':'android');

            isBusy.value = true;
            busySinceRef.current = Date.now();
            scheduleOnRN(setIsScanning, true);
            const b64 = uint8ToBase64(faceCrop);
            scheduleOnRN(handleEmbedding, b64, face.trackingId, requestScope, now);
          } catch {
            scheduleOnRN(handleRegistrationCropFailure,requestScope);
          } finally {
            try {
              resized?.dispose?.();
            } catch {}
          }
          return;
        }

        // ---------- RECOGNIZE MODE (auto-scan) ----------
        if (lastTargetPoseRef.current !== null) {
          lastTargetPoseRef.current = null;
          poseHoldStartRef.current = 0;
          lastDetectedPoseRef.current = "none";
          ovalHoldStartRef.current = 0;
          ovalInsideRef.current = false;
        }

        if (!autoScan) return;

        const now = Date.now();
        if (now - lastRunRef.current < Math.min(minIntervalMs, 80)) return;
        lastRunRef.current = now;

        const faces = faceDetector.detectFaces(frame);
        if (faces.length !== 1) {
            liveAllowed.value = false;
            scheduleOnRN(handleObservation, { count: faces.length, yaw: 0, centered: false, at: now });
          if (ovalInsideRef.current) {
            ovalInsideRef.current = false;
            ovalHoldStartRef.current = 0;
            scheduleOnRN(handleOvalChange, false);
          }
          return;
        }

        const face = faces.reduce((a, b) =>
          a.bounds.width * a.bounds.height > b.bounds.width * b.bounds.height
            ? a
            : b,
        );

        const geometry=uprightDetection(face.bounds,face.landmarks,face.frameWidth,face.frameHeight,frame.orientation,DETECTOR_COORDINATES_ARE_RAW);
          const faceWidth=geometry.width,faceHeight=geometry.height;
          const guidance=assessPreviewGuide(geometry.box,faceWidth,faceHeight,measuredPreview.value.width,measuredPreview.value.height);
          if(guidance.inside!==ovalInsideRef.current){ovalInsideRef.current=guidance.inside;scheduleOnRN(handleOvalChange,guidance.inside);}
          scheduleOnRN(handleObservation, { count: faces.length, trackingId: face.trackingId, yaw: getYawAngle(face), leftEye: face.leftEyeOpenProbability, rightEye: face.rightEyeOpenProbability, centered: guidance.inside, guidance: guidance.message, at: now });
          if (!liveAllowed.value) return;


        // -------- OVAL GATE (recognize mode too) --------
        if (requireOvalRef.current) {
          const inside = guidance.inside;

          if (inside !== ovalInsideRef.current) {
            ovalInsideRef.current = inside;
            scheduleOnRN(handleOvalChange, inside);
          }

          if (!inside) {
            ovalHoldStartRef.current = 0;
            return;
          }

          if (ovalHoldStartRef.current === 0) {
            ovalHoldStartRef.current = now;
          }
          if (now - ovalHoldStartRef.current < ovalDwellRef.current) {
            return;
          }
        }

        // -------- CAPTURE --------
        // The closed frame needed for the blink must never become an attendance crop.
        if (!((face.leftEyeOpenProbability ?? -1) >= .65 && (face.rightEyeOpenProbability ?? -1) >= .65)) return;
        ovalHoldStartRef.current = 0;

        let resized: any = null;
        try {
          resized = resizer.resize(frame);
          const fullBuffer = new Uint8Array(resized.getPixelBuffer());
          const faceCrop = alignedFaceCrop(fullBuffer,geometry.box,faceWidth,faceHeight,frame.orientation,frame.isMirrored,geometry.eyes,DETECTOR_COORDINATES_ARE_RAW?'ios':'android');

          isBusy.value = true;
          busySinceRef.current = Date.now();
          scheduleOnRN(setIsScanning, true);
          const b64 = uint8ToBase64(faceCrop);
          scheduleOnRN(handleEmbedding, b64, face.trackingId);
        } finally {
          try {
            resized?.dispose?.();
          } catch {}
        }
      } finally {
        frame.dispose();
      }
    },
  });

  return { device, frameOutput, isScanning, livenessPrompt };
}
