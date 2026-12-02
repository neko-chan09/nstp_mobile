import {getModel} from '../../ml/faceEmbedding';
import { registerFace } from '../../lib/offline/faceSync';
import IdentityVerificationGate from '../../components/IdentityVerificationGate';
import type {IdentityVerification} from '../../lib/identityVerification';
// src/screens/student/FaceRegistrationScreen.tsx
import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  View,
  Text,
  StyleSheet,
  Pressable,
  Alert,
  ActivityIndicator,
  StatusBar,
} from "react-native";
import { Camera, useCameraPermission } from "react-native-vision-camera";
import { Ionicons } from "@expo/vector-icons";

import { useFaceRecognition } from "../../hooks/useFaceRecognition";
import { api } from "../../api/client";
import { useAuth } from "../../contexts/AuthContext";
import {
  ALL_POSES,
  type FacePose,
  type PoseEmbeddings,
} from "../../types/face";
import { colors, spacing, typography } from "../../styles";

interface PoseStep {
  pose: FacePose;
  label: string;
  instruction: string;
}

const POSE_STEPS: PoseStep[] = [
  { pose: "front", label: "Front", instruction: "Look straight at the camera" },
  { pose: "left", label: "Left", instruction: "Slowly turn your face to your left" },
  { pose: "right", label: "Right", instruction: "Slowly turn your face to your right" },
];

const CAPTURE_COOLDOWN_MS = 800;

const FaceRegistrationScreen: React.FC<{ navigation: any }> = ({
  navigation,
}) => {
  const { hasPermission, requestPermission } = useCameraPermission();
  const [permissionDenied, setPermissionDenied] = useState(false);

  const { user, refreshUser } = useAuth() as any;
  const [identityApproval,setIdentityApproval]=useState<{owner:string;status:IdentityVerification}|null>(null);
  const identityApproved=identityApproval?.owner===String(user?.id)&&identityApproval.status.status==='approved';

  useEffect(() => {
    if (hasPermission || !identityApproved) return;
    (async () => {
      const granted = await requestPermission();
      if (!granted) setPermissionDenied(true);
    })();
  }, [hasPermission, requestPermission,identityApproved]);

  const [stepIndex, setStepIndex] = useState(0);
  const [captured, setCaptured] = useState<
    Partial<Record<FacePose, Float32Array>>
  >({});
  const [detectedPose, setDetectedPose] = useState<FacePose | "none">("none");
  const [faceInOval, setFaceInOval] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveSeconds,setSaveSeconds]=useState(0);
  useEffect(()=>{if(!saving){setSaveSeconds(0);return;}const start=Date.now();const timer=setInterval(()=>setSaveSeconds(Math.floor((Date.now()-start)/1000)),1000);return ()=>clearInterval(timer);},[saving]);
  const [scanNotice, setScanNotice] = useState("");
  useEffect(() => { if(!scanNotice)return;const timer=setTimeout(()=>setScanNotice(""),450);return ()=>clearTimeout(timer); }, [scanNotice]);

  // Face can only be registered once. Check the server before opening the camera.
  const [checking, setChecking] = useState(true);
  const [modelReady,setModelReady]=useState(false);
  const [modelError,setModelError]=useState('');
  const warmModel=useCallback(()=>{setModelError('');void getModel().then(()=>setModelReady(true)).catch(()=>setModelError('The face scanner could not start. Please retry.'));},[]);
  useEffect(()=>{warmModel();},[warmModel]);
  const [alreadyRegistered, setAlreadyRegistered] = useState(false);
  const [reviewRequired,setReviewRequired]=useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await api.get("/student/face-status", {timeout:6000});
        if (!cancelled) {setAlreadyRegistered(!!res.data?.data?.has_face);setReviewRequired(!!res.data?.data?.needs_review);}
      } catch {
        // If the check fails, let the server (409) be the final guard.
      } finally {
        if (!cancelled) setChecking(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [user?.id]);

  const currentStep = POSE_STEPS[stepIndex];
  const allCaptured = stepIndex >= POSE_STEPS.length;
  const lastCaptureAtRef = useRef(0);
  useEffect(()=>{setStepIndex(0);setCaptured({});setScanNotice('');setAlreadyRegistered(false);setChecking(true);lastCaptureAtRef.current=0;},[user?.id]);

  const [previewSize,setPreviewSize] = useState({width:0,height:0});
  const { device, frameOutput, isScanning, livenessPrompt } = useFaceRecognition({
    mode: "register",
    captureOwner: user?.id,
    previewSize,
    autoScan: identityApproved && modelReady && !allCaptured && !alreadyRegistered && !saving,
    targetPose:
      !identityApproved || allCaptured || alreadyRegistered ? null : currentStep!.pose,
    onPoseChange: setDetectedPose,
    onOvalStateChange: setFaceInOval,
    onCaptured: (embedding) => {
      if(!identityApproved)return;
      const now = Date.now();
      if (now - lastCaptureAtRef.current < CAPTURE_COOLDOWN_MS) return;
      lastCaptureAtRef.current = now;

      const pose = POSE_STEPS[stepIndex]?.pose;
      if (!pose) return;

      const next = POSE_STEPS[stepIndex + 1];
      setScanNotice(next ? `${POSE_STEPS[stepIndex].label} scan done! Now turn to your ${next.pose}.` : "All three scans are done!");
      setCaptured((prev) => ({ ...prev, [pose]: embedding }));
      setDetectedPose("none");
      setFaceInOval(false);
      setStepIndex((i) => i + 1);
    },
  });

  // Auto-upload once all 3 poses captured
  useEffect(() => {
    if (allCaptured && !saving) {
      handleSave();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allCaptured]);

  const handleSave = useCallback(async () => {
    if(!identityApproved){setCaptured({});setStepIndex(0);return;}
    const { front, left, right } = captured;
    if (!front || !left || !right) return;

    setSaving(true);
    try {
      const payload: PoseEmbeddings = { front, left, right };

      const registration = await registerFace(user.id, payload);
      if (registration === 'already_registered') throw Object.assign(new Error('Face already registered.'), {response: {status: 409}});

      // Registration is already confirmed. Profile refresh must not delay success.
      void Promise.resolve(refreshUser?.()).catch(() => {});

      Alert.alert(registration === "saved_offline" ? "Registration pending" : "Registration confirmed", registration === "saved_offline" ? "Your scans are saved on this phone, but registration is not finished. Connect online to confirm your identity and prepare offline attendance. These pending scans cannot be used as a registered face yet." : "Face registered successfully and saved for offline use. Open your class and refresh offline setup to download the attendance session before disconnecting.", [
        { text: "OK", onPress: () => navigation.goBack() },
      ]);
    } catch (err: any) {
      if(err?.response?.data?.code==='IDENTITY_APPROVAL_REQUIRED'){
        setIdentityApproval(null);setCaptured({});setStepIndex(0);lastCaptureAtRef.current=0;
        Alert.alert('Faculty approval required',err.response.data.message||'Please refresh your identity approval with your assigned faculty.');
        return;
      }
      // Already registered: do NOT retry, just tell the user and leave.
      if (err?.response?.status === 409 && !['ACCOUNT_CHANGED','FACE_NOT_MATCHED','FACE_ALREADY_LINKED','FACE_PIPELINE_REVIEW_REQUIRED','FACE_TEMPLATE_REVIEW_REQUIRED'].includes(err?.response?.data?.code)) {
        setAlreadyRegistered(true);
        void Promise.resolve(refreshUser?.()).catch(() => {});
        Alert.alert(
          "Already Registered",
          err?.response?.data?.message ||
            "Your face is already registered. Contact your admin to reset it.",
          [{ text: "OK", onPress: () => navigation.goBack() }],
        );
        return;
      }
      const msg =
        err?.response?.data?.message ||
        err?.message ||
        "Failed to register face.";
      Alert.alert("Error", msg);
      setCaptured({});
      setStepIndex(0);
      lastCaptureAtRef.current = 0;
    } finally {
      setSaving(false);
    }
  }, [captured, navigation, refreshUser, user?.id,identityApproved]);

  const handleStartOver = () => {
    setScanNotice("");
    setStepIndex(0);
    setCaptured({});
    setDetectedPose("none");
    setFaceInOval(false);
    lastCaptureAtRef.current = 0;
  };

  if(!identityApproved&&!alreadyRegistered)return <IdentityVerificationGate userId={user?.id} onApproved={status=>setIdentityApproval({owner:String(user?.id),status})} onBack={()=>navigation.goBack()}/>;
  if(modelError)return <View style={styles.center}><Text style={styles.centerText}>{modelError}</Text><Pressable style={styles.secondaryButton} onPress={warmModel}><Text style={styles.buttonText}>Retry scanner</Text></Pressable></View>;
  if(!modelReady&&!alreadyRegistered)return <View style={styles.center}><ActivityIndicator color="#fff" size="large"/><Text style={styles.centerText}>Preparing face scanner…</Text></View>;
  if (alreadyRegistered) {
    return (
      <View style={styles.center}>
        <Ionicons name="checkmark-circle" size={72} color={colors.green[400]} />
        <Text style={[styles.centerText, { fontSize: 18, marginTop: 12 }]}>
          {reviewRequired ? "Face registration needs review" : "Face already registered"}
        </Text>
        <Text style={[styles.centerText, { marginTop: 8, opacity: 0.8 }]}>
          {reviewRequired ? "Your registration used an older scanner. Ask the NSTP office to verify and reset it, then capture all three poses using the updated app." : "Your face can only be registered once. If it needs to be changed, please contact your administrator."}
        </Text>
        <Pressable
          style={[styles.secondaryButton, { marginTop: 24 }]}
          onPress={() => navigation.goBack()}
        >
          <Text style={styles.buttonText}>Go back</Text>
        </Pressable>
      </View>
    );
  }

  if (!hasPermission) {
    return (
      <View style={styles.center}>
        <Text style={styles.centerText}>
          {permissionDenied
            ? "Camera permission was denied."
            : "Requesting camera permission..."}
        </Text>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.center}>
        <Text style={styles.centerText}>No camera found</Text>
      </View>
    );
  }

  let statusText: string;
  if (allCaptured) statusText = saving ? (saveSeconds>=6 ? `Scans complete. Waiting for server confirmation (${saveSeconds}s)...` : "Scans complete. Checking and saving securely...") : "All three scans are done!";
  else if (scanNotice) statusText = scanNotice;
  else if (isScanning) statusText = livenessPrompt || "Checking face samples…";
  else statusText = livenessPrompt || currentStep!.instruction;

  // Oval border color reflects framing state
  const ovalColor = allCaptured
    ? colors.green[500]
    : isScanning
    ? colors.primary[500]
    : faceInOval
    ? colors.green[400]
    : "rgba(255,255,255,0.5)";

  return (
    <View style={styles.container} onLayout={event => setPreviewSize(event.nativeEvent.layout)}>
      <StatusBar barStyle="light-content" />
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive
        outputs={[frameOutput]} resizeMode="cover"
      />

      {/* Oval guide overlay */}
      <View style={styles.ovalWrap} pointerEvents="none">
        <View style={[styles.oval, { borderColor: ovalColor }]} />
      </View>

      <View style={styles.progressRow}>
        {POSE_STEPS.map((step, i) => {
          const done = captured[step.pose] != null;
          const isCurrent = i === stepIndex;
          return (
            <View
              key={step.pose}
              style={[
                styles.progressPill,
                done && styles.progressPillDone,
                isCurrent && !done && styles.progressPillCurrent,
              ]}
            >
              <Text
                style={[
                  styles.progressPillText,
                  isCurrent && !done && styles.progressPillTextCurrent,
                ]}
              >
                {done && <Ionicons name="checkmark" size={15} color="#fff" />}{done ? " " : ""}{step.label}
              </Text>
            </View>
          );
        })}
      </View>

      <View style={styles.overlay}>
        <View style={styles.statusRow}>
          <Ionicons
            name={
              allCaptured
                ? "checkmark-circle"
                : faceInOval
                ? "checkmark-circle"
                : "scan-outline"
            }
            size={18}
            color={
              allCaptured || faceInOval ? colors.green[400] : "#FFFFFF"
            }
          />
          <Text style={styles.status}>{statusText}</Text>
        </View>

        {saving ? (
          <ActivityIndicator color="#fff" size="large" />
        ) : (
          !allCaptured &&
          stepIndex > 0 && (
            <Pressable style={styles.secondaryButton} onPress={handleStartOver}>
              <Text style={styles.buttonText}>Start over</Text>
            </Pressable>
          )
        )}
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#000" },
  center: {
    flex: 1,
    backgroundColor: "#000",
    alignItems: "center",
    justifyContent: "center",
    padding: 24,
  },
  centerText: { color: "#fff", textAlign: "center" },

  /* Oval guide - matches AttendanceScanModal's faceFrame (260x320) */
  ovalWrap: {
    ...StyleSheet.absoluteFillObject,
    alignItems: "center",
    justifyContent: "center",
  },
  oval: {
    width: 260,
    height: 320,
    borderRadius: 160,
    borderWidth: 3,
  },

  progressRow: {
    position: "absolute",
    top: 60,
    left: 20,
    right: 20,
    flexDirection: "row",
    justifyContent: "center",
    gap: 8,
  },
  progressPill: {
    backgroundColor: "rgba(0,0,0,0.6)",
    borderRadius: 16,
    paddingVertical: 8,
    paddingHorizontal: 14,
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.2)",
  },
  progressPillCurrent: { borderColor: "#2563eb" },
  progressPillDone: {
    backgroundColor: "rgba(37,99,235,0.5)",
    borderColor: "#2563eb",
  },
  progressPillText: { color: "#fff", fontWeight: "600", fontSize: 13 },
  progressPillTextCurrent: { color: "#93c5fd" },
  overlay: {
    position: "absolute",
    bottom: 40,
    left: 20,
    right: 20,
    backgroundColor: "rgba(0,0,0,0.6)",
    borderRadius: 12,
    padding: 16,
    alignItems: "center",
  },
  statusRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  status: { color: "#fff", textAlign: "center", fontSize: 15 },
  secondaryButton: {
    marginTop: 12,
    backgroundColor: "#374151",
    borderRadius: 8,
    paddingVertical: 10,
    paddingHorizontal: 24,
  },
  buttonText: { color: "#fff", fontWeight: "600" },
});

export default FaceRegistrationScreen;
