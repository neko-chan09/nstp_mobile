import {faceAttendanceFeedback} from '../../utils/faceAttendanceFeedback';
// src/screens/student/AttendanceScanModal.tsx
import React, { useEffect, useRef, useState } from "react";
import {
  View,
  Text,
  StyleSheet,
  Modal,
  ActivityIndicator,
  TouchableOpacity,
  Alert,
} from "react-native";
import { Camera, useCameraPermission } from "react-native-vision-camera";
import { Ionicons } from "@expo/vector-icons";

import { useFaceRecognition } from "../../hooks/useFaceRecognition";
import { useAuth } from "../../contexts/AuthContext";
import { submitCheckIn } from "../../lib/offline/faceCheckIn";
import {
  LocationService,
  getAccurateLocation,
  describeLocationFailure,
} from "../../services/LocationService";
import { colors, spacing, typography } from "../../styles";
import { attendanceCache } from "../../utils/attendanceCache";

interface AttendanceScanModalProps {
  eventType?:"time_in"|"time_out";
  visible: boolean;
  sessionData: any;
  onSuccess: (log: any) => void;
  onClose: () => void;
  onError?: (message: string) => void;
}

type ScanStatus = "idle" | "scanning" | "processing" | "success" | "failed";

const AttendanceScanModal: React.FC<AttendanceScanModalProps> = ({
  visible,
  eventType="time_in",
  sessionData,
  onSuccess,
  onClose,
  onError = (msg) => Alert.alert("Error", msg),
}) => {
  const permission = useCameraPermission();
  const { user } = useAuth() as any;

  const [status, setStatus] = useState<ScanStatus>("idle");
  const [message, setMessage] = useState("Position your face in the frame");
  const [error, setError] = useState<string | null>(null);
  const [attempts, setAttempts] = useState(0);
  const lastSubmitRef = useRef(0);
  const isSubmittingRef = useRef(false);

  useEffect(() => {
    if (visible && !permission.hasPermission) {
      permission.requestPermission();
    }
  }, [visible, permission.hasPermission]);

  useEffect(() => {
    if (visible) {
      setStatus("scanning");
      setMessage("Position your face in the frame");
      setError(null);
      setAttempts(0);
      isSubmittingRef.current = false;
      lastSubmitRef.current = 0;
    }
  }, [visible]);

  const handleEmbedding = async (embedding: Float32Array) => {
    if (!sessionData?.class_id) return;
    if (isSubmittingRef.current) return;

    const now = Date.now();
    if (now - lastSubmitRef.current < 1500) return;
    lastSubmitRef.current = now;
    isSubmittingRef.current = true;

    setStatus("processing");
    setMessage("Verifying your face…");

    try {
      // ============================================================
      // Acquire accurate location BEFORE calling the server
      // ============================================================
      let latitude: number | undefined;
      let longitude: number | undefined;
      let accuracy: number | undefined;

      if (sessionData?.require_location) {
        setMessage("Getting your location…");

        const loc = await getAccurateLocation({
          targetAccuracy: 10, // aim for a fresh, precise fix
          maxAcceptable: 25, // reject weak readings
          timeoutMs: 20000,
          geofenceRadius: Number(sessionData?.geofence_radius) || undefined,
        });

        if (!loc.ok) {
          const human = describeLocationFailure(loc.reason, loc.accuracy);
          setStatus("failed");
          setMessage("Location check failed");
          setError(human);
          setAttempts((a) => a + 1);

          // Longer cooldown for GPS failures — user needs to move
          setTimeout(() => {
            if (!visible) return;
            setStatus("scanning");
            setMessage("Position your face in the frame");
            setError(null);
          }, 4000);
          return;
        }

        latitude = loc.latitude;
        longitude = loc.longitude;
        accuracy = loc.accuracy;

        if (loc.accuracy > 50) {
          // Warn but continue — server may still accept
          setMessage(`Low GPS accuracy (±${Math.round(loc.accuracy)}m)`);
        } else {
          setMessage("Verifying your face…");
        }
      }

      // Online -> server verifies. Offline -> verified on-device and queued for sync.
      const response = await submitCheckIn({
        eventType,
        capturedAt: now,
        userId: user?.id,
        classId: sessionData.class_id,
        sessionId: sessionData.id,
        embedding,
        session: sessionData,
        location:
          latitude !== undefined && longitude !== undefined
            ? { latitude, longitude, accuracy }
            : undefined,
      });

      // ============================================================
      // Handle response
      // ============================================================
      if (response?.match === true) {
        setStatus("success");
        setMessage(response.queued ? "Saved offline - pending server face verification" : response.data?.review_status === "pending" ? "Saved - Pending faculty approval" : "Face matched - attendance recorded");
        // Queued check-ins are marked as done by the sync once the server accepts them.
        if (sessionData?.id && !response.queued && eventType!=="time_out") {
          await attendanceCache.markCheckedIn(sessionData.id,user?.id);
        }
        onSuccess(response.data);
        setTimeout(onClose, 1400);
        return;
      }

      // Geofence rejection
      const locStatus = response?.location_status;
      if (locStatus?.enabled && locStatus.within === false) {
        const distance = locStatus.distance ?? "?";
        const radius = locStatus.radius ?? 100;
        setStatus("failed");
        setMessage(
          `Outside attendance zone · ${Math.round(
            Number(distance),
          )}m away (max ${radius}m)`,
        );
        setError(response.message);
        setAttempts((a) => a + 1);

        setTimeout(() => {
          if (!visible) return;
          setStatus("scanning");
          setMessage("Position your face in the frame");
        }, 3500);
        return;
      }

      // Generic face failure
      setStatus("failed");
      setMessage(
        faceAttendanceFeedback(response,user),
      );
      setAttempts((a) => a + 1);
      setTimeout(() => {
        if (!visible) return;
        setStatus("scanning");
        setMessage("Position your face in the frame");
      }, response?.code === 'FACE_NOT_MATCHED' ? 5000 : 2000);
    } catch (err: any) {
      const msg =
        err?.response?.data?.message || err?.message || "Check-in failed";
      setStatus("failed");
      setError(msg);
      setMessage("Could not verify face");
      setAttempts((a) => a + 1);
      onError(msg);
      setTimeout(() => {
        if (!visible) return;
        setStatus("scanning");
        setMessage("Position your face in the frame");
        setError(null);
      }, 2200);
    } finally {
      isSubmittingRef.current = false;
    }
  };

  const { device, frameOutput, livenessPrompt } = useFaceRecognition({
    mode: "recognize",
    captureOwner: user?.id,
    autoScan: visible && status === "scanning",
    minIntervalMs: 500,
    onEmbedding: handleEmbedding,
  });

  if (!visible) return null;

  if (!permission.hasPermission) {
    return (
      <Modal visible transparent animationType="fade">
        <View style={styles.modalBg}>
          <View style={styles.centerCard}>
            <Ionicons
              name="camera-outline"
              size={48}
              color={colors.primary[500]}
            />
            <Text style={styles.centerTitle}>Camera Access Required</Text>
            <TouchableOpacity
              style={styles.primaryBtn}
              onPress={() => permission.requestPermission()}
            >
              <Text style={styles.primaryBtnText}>Grant Permission</Text>
            </TouchableOpacity>
            <TouchableOpacity onPress={onClose}>
              <Text style={styles.cancelText}>Cancel</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>
    );
  }

  if (!device) return null;

  const statusColor = {
    idle: colors.gray[500],
    scanning: colors.primary[500],
    processing: colors.yellow[500],
    success: colors.green[500],
    failed: colors.red[500],
  }[status];

  return (
    <Modal visible={visible} animationType="slide" onRequestClose={onClose}>
      <View style={styles.container}>
        <Camera
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={visible}
          outputs={[frameOutput]}
        />

        <View style={styles.topBar}>
          <TouchableOpacity
            style={styles.closeBtn}
            onPress={onClose}
            disabled={status === "processing"}
          >
            <Ionicons name="close" size={22} color="#fff" />
          </TouchableOpacity>
          <Text style={styles.topTitle}>{eventType==="time_out"?"Attendance Time-out":"Attendance Time-in"}</Text>
          <View style={{ width: 40 }} />
        </View>

        <View style={styles.centerOverlay} pointerEvents="none">
          <View
            style={[
              styles.faceFrame,
              {
                borderColor:
                  status === "failed"
                    ? colors.red[500]
                    : status === "success"
                    ? colors.green[500]
                    : "rgba(255,255,255,0.85)",
              },
            ]}
          >
            {status === "success" && (
              <Ionicons
                name="checkmark-circle"
                size={72}
                color={colors.green[500]}
              />
            )}
          </View>
        </View>

        <View style={styles.bottomBar}>
          <View style={[styles.pill, { borderColor: statusColor }]}>
            {status === "processing" && (
              <ActivityIndicator size="small" color={statusColor} />
            )}
            <Text style={styles.pillText}>{status === "scanning" ? livenessPrompt : message}</Text>
          </View>
          {attempts > 0 && status !== "success" && (
            <Text style={styles.attemptsText}>Attempt {attempts + 1}</Text>
          )}
          {error && (
            <Text style={styles.errorText} numberOfLines={3}>
              {error}
            </Text>
          )}
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#000" },
  modalBg: {
    flex: 1,
    backgroundColor: "rgba(0,0,0,0.85)",
    justifyContent: "center",
    alignItems: "center",
    padding: spacing.lg,
  },
  centerCard: {
    width: "100%",
    maxWidth: 340,
    backgroundColor: "#fff",
    borderRadius: 24,
    padding: spacing.xl,
    alignItems: "center",
    gap: spacing.md,
  },
  centerTitle: { ...typography.h3, color: colors.navy[900] },
  primaryBtn: {
    backgroundColor: colors.primary[500],
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    borderRadius: 12,
    width: "100%",
    alignItems: "center",
  },
  primaryBtnText: { color: "#fff", fontWeight: "600" },
  cancelText: { color: colors.gray[500], marginTop: spacing.sm },
  topBar: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    paddingTop: 52,
    paddingBottom: spacing.md,
    paddingHorizontal: spacing.md,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: "rgba(0,0,0,0.5)",
  },
  closeBtn: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: "rgba(255,255,255,0.15)",
    alignItems: "center",
    justifyContent: "center",
  },
  topTitle: { color: "#fff", fontWeight: "600", fontSize: 16 },
  centerOverlay: {
    ...StyleSheet.absoluteFillObject,
    alignItems: "center",
    justifyContent: "center",
  },
  faceFrame: {
    width: 260,
    height: 320,
    borderRadius: 160,
    borderWidth: 3,
    alignItems: "center",
    justifyContent: "center",
  },
  bottomBar: {
    position: "absolute",
    bottom: 40,
    left: 20,
    right: 20,
    alignItems: "center",
    gap: 8,
  },
  pill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 24,
    borderWidth: 1.5,
    backgroundColor: "rgba(0,0,0,0.65)",
  },
  pillText: { color: "#fff", fontSize: 14, fontWeight: "500" },
  attemptsText: { color: "rgba(255,255,255,0.6)", fontSize: 12 },
  errorText: {
    color: colors.red[300],
    fontSize: 12,
    textAlign: "center",
    paddingHorizontal: 12,
  },
});

export default AttendanceScanModal;