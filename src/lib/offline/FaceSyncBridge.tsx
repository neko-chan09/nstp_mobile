import {Alert} from 'react-native';
// src/lib/offline/FaceSyncBridge.tsx
// Render once inside <AuthProvider> so sync knows who the user is.
import { useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useAuth } from "../../contexts/AuthContext";
import { startFaceSync } from "./faceSync";

export default function FaceSyncBridge() {
  const { user } = useAuth() as any;
  const queryClient = useQueryClient();
  const isStudent = !user?.role || user.role === "student"; // adjust to your role field

  useEffect(() => {
    if (!user?.id || !isStudent) return;
    return startFaceSync(user.id, (report) => {
      void queryClient.invalidateQueries({ queryKey: ["student", "attendance", "history"] });
      if(report.registrationRejected) Alert.alert("Face registration needs review", report.registrationRejected);
    });
  }, [user?.id, isStudent]);

  return null;
}