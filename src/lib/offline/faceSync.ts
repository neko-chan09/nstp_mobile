import {FACE_PIPELINE_VERSION} from '../../ml/facePipeline';
import {savePair,readPair} from './attendancePairs';
import { getAuthSnapshot, isCurrentAccount } from './account';
import type { AxiosRequestConfig } from 'axios';
// src/lib/offline/faceSync.ts
// Online is the source of truth. Local state is only trusted while offline,
// and every reconnect re-checks /student/face-status before anything is synced.
import { useEffect, useState } from "react";
import { AppState } from "react-native";
import NetInfo from "@react-native-community/netinfo";

import { api, faceApi, studentApi } from "../../api/client";
import { attendanceCache } from "../../utils/attendanceCache";
import { decodeEmbedding, normalize } from "../../ml/faceMatch";
import type { FacePose } from "../../types/face";
import {
  clearTemplate,
  getMeta,
  getQueue,
  loadTemplate,
  notifyFaceState,
  saveTemplate,
  setMeta,
  subscribeFaceState,
  updateQueue,
} from "./faceStore";

type Poses = Record<FacePose, Float32Array>;
type UserId = string | number;

export async function isOnline() {
  const s = await NetInfo.fetch();
  return !!s.isConnected && s.isInternetReachable !== false;
}
export const isNetworkError = (e: any) => !e?.response;

// ---------- server calls ----------
export async function fetchServerFaceStatus(config?: AxiosRequestConfig): Promise<boolean> {
  const res = await api.get("/student/face-status", { timeout: 6000, ...config });
  return !!res.data?.data?.has_face;
}

// NEW endpoint (see backend notes): returns the student's OWN stored embeddings.
async function fetchServerTemplate(config?: AxiosRequestConfig): Promise<Poses | null> {
  try {
    const res = await api.get("/student/face-template", { timeout: 10000, ...config });
    if(res.data?.pipeline_version!==FACE_PIPELINE_VERSION)return null;
    const d = res.data?.data;
    if (!['front', 'left', 'right'].every(pose => Array.isArray(d?.[pose]) && d[pose].length === 192 && d[pose].every((value: unknown) => typeof value === 'number' && Number.isFinite(value)))) return null;
    return {
      front: normalize(Float32Array.from(d.front)),
      left: normalize(Float32Array.from(d.left)),
      right: normalize(Float32Array.from(d.right)),
    };
  } catch {
    return null;
  }
}

// ---------- registration ----------
export type RegistrationState = "registered" | "pending" | "none";

/** Server answer wins when online; cached answer is used only when offline. */
export async function resolveRegistrationState(
  userId: UserId,
): Promise<RegistrationState> {
  if (await isOnline()) {
    try {
      const has = await fetchServerFaceStatus();
      await setMeta(userId, { serverHasFace: has, checkedAt: Date.now() });
      if (has) {
        syncFaceData(userId).catch(() => {}); // pull template, drop stale local one
        return "registered";
      }
      return (await loadTemplate(userId))?.source === "local" ? "pending" : "none";
    } catch {
      // fall through to cache
    }
  }
  const meta = await getMeta(userId);
  if (meta.serverHasFace) return "registered";
  return (await loadTemplate(userId))?.source === "local" ? "pending" : "none";
}

export type RegisterResult = "uploaded" | "saved_offline" | "already_registered";

/** Throws for real server errors (409/422/â€¦); handles "no network" by saving locally. */
export async function registerFace(
  userId: UserId,
  poses: Poses,
): Promise<RegisterResult> {
  const auth = await getAuthSnapshot();
  if (!auth || auth.userId !== String(userId)) throw new Error('Sign in again before registering your face.');
  if (await isOnline()) {
    try {
      await faceApi.registerEmbeddings(poses, {headers: {Authorization: `Bearer ${auth.token}`}});
      await saveTemplate(userId, "server", poses);
      await setMeta(userId, { serverHasFace: true, checkedAt: Date.now() });
      return "uploaded";
    } catch (err) {
      if (!isNetworkError(err)) throw err;
    }
  }
  const meta = await getMeta(userId);
  if (meta.serverHasFace === true) return "already_registered";
  await saveTemplate(userId, "local", poses); // pending upload
  return "saved_offline";
}

// ---------- sync ----------
export interface SyncReport {
  ok: boolean;
  serverHasFace: boolean | null;
  uploadedRegistration: boolean;
  discardedLocal: boolean;
  registrationRejected?: string;
  flushed: number;
  rejected: number;
}

const inFlight = new Map<string, Promise<SyncReport>>();
export function syncFaceData(userId: UserId): Promise<SyncReport> {
  const key = String(userId);
  let job = inFlight.get(key);
  if (!job) { job = runSync(userId).finally(() => { inFlight.delete(key); }); inFlight.set(key, job); }
  return job;
}

async function runSync(userId: UserId): Promise<SyncReport> {
  const report: SyncReport = {
    ok: false,
    serverHasFace: null,
    uploadedRegistration: false,
    discardedLocal: false,
    flushed: 0,
    rejected: 0,
  };
  const auth = await getAuthSnapshot();
  if (!auth || auth.userId !== String(userId) || !(await isOnline())) return report;
  const authConfig = {headers: {Authorization: `Bearer ${auth.token}`}};

  // 1) Ask the server first. Everything below depends on this answer.
  let has: boolean;
  try {
    has = await fetchServerFaceStatus(authConfig);
  } catch {
    return report;
  }
  await setMeta(userId, { serverHasFace: has, checkedAt: Date.now() });

  const local = await loadTemplate(userId);

  if (has) {
    // Server already has a face -> it wins. Drop any offline-only registration.
    if (local?.source === "local") report.discardedLocal = true;
    await refreshTemplateFromServer(userId, local?.source === "server" ? local : null, authConfig);
  } else if (local?.source === "local") {
    // Registered offline and the server still has nothing -> upload it.
    try {
      await faceApi.registerEmbeddings(local.poses, authConfig);
      await saveTemplate(userId, "server", local.poses);
      await setMeta(userId, { serverHasFace: true, checkedAt: Date.now() });
      report.uploadedRegistration = true;
      has = true;
    } catch (err: any) {
      if(['FACE_PIPELINE_REVIEW_REQUIRED','FACE_TEMPLATE_REVIEW_REQUIRED'].includes(err?.response?.data?.code)){report.registrationRejected=err.response.data.message;return report;}
      if (isNetworkError(err) || err?.response?.status === 401 || err?.response?.status === 429 || err?.response?.status >= 500) return report; // keep pending data for a later retry
      if (err?.response?.status === 409 && err?.response?.data?.code !== 'FACE_ALREADY_LINKED') {
        report.discardedLocal = true; // somebody registered meanwhile -> server wins
        await setMeta(userId, { serverHasFace: true, checkedAt: Date.now() });
        await refreshTemplateFromServer(userId, null, authConfig);
        has = true;
      } else {
        report.registrationRejected =
          err?.response?.data?.message || "Server rejected the face registration.";
        await clearTemplate(userId);
        await setMeta(userId, { serverHasFace: false, checkedAt: Date.now() });
        has = false;
      }
    }
  } else if (local?.source === "server") {
    // Had a server template but the server says no face anymore (admin reset).
    await clearTemplate(userId);
  }

  report.serverHasFace = has;
  report.ok = true;

  if (has) {
    const r = await flushQueue(userId, authConfig);
    report.flushed = r.flushed;
    report.rejected = r.rejected;
  } else {
    const q = await getQueue(userId);
    const n = q.filter((i) => i.status === "pending").length;
    if (n > 0) {
      await updateQueue(userId, (items) =>
        items.map((i) =>
          i.status === "pending"
            ? { ...i, status: "rejected", reason: "Face registration is no longer active." }
            : i,
        ),
      );
      report.rejected = n;
    }
  }
  notifyFaceState();
  return report;
}

async function refreshTemplateFromServer(
  userId: UserId,
  existing: { poses: Poses } | null,
  config?: AxiosRequestConfig,
) {
  const fresh = await fetchServerTemplate(config);
  if (fresh) await saveTemplate(userId, "server", fresh);
  // A failed refresh must never extend an old templateâ€™s offline expiry.
}

async function flushQueue(userId: UserId, config?: AxiosRequestConfig) {
  const out = { flushed: 0, rejected: 0 };
  const queue = (await getQueue(userId)).filter((i) => i.status === "pending").sort((a,b)=>(a.eventType==='time_out'?1:0)-(b.eventType==='time_out'?1:0)||a.capturedAt-b.capturedAt);

  for (const item of queue) {
    if (!(await isCurrentAccount(userId))) break;
    if (item.sessionId == null) {
      await markRejected(userId, item.clientId, 'This older queued check-in has no session id. Ask your instructor to review it.');
      out.rejected++; continue;
    }
    if(item.eventType==='time_out'){
      const remaining=await getQueue(userId);
      if(remaining.some(i=>i.status==='pending'&&String(i.sessionId)===String(item.sessionId)&&(i.eventType||'time_in')==='time_in'))continue;
      const pair=await readPair(userId,item.sessionId);
      if(pair.inSync==='rejected'){await markRejected(userId,item.clientId,'Time-in was rejected. Ask faculty to review both scans.');out.rejected++;continue;}
    }

    try {
      const res = await studentApi.checkIn({
        event_type:item.eventType||'time_in',session_version:item.sessionVersion??1,clock_suspect:item.clockSuspect??false,
        class_id: Number(item.classId),
        session_id: Number(item.sessionId),
        embedding: Array.from(decodeEmbedding(item.embedding)),
        pipeline_version: item.pipelineVersion || 'legacy',
        client_id: item.clientId,
        captured_at: new Date(item.capturedAt).toISOString(),
        offline: true,
        ...(item.latitude !== undefined && item.longitude !== undefined
          ? { latitude: item.latitude, longitude: item.longitude, accuracy: item.accuracy }
          : {}),
      }, config);

      if (!(await isCurrentAccount(userId))) break;
      if (res?.match === true) {
        await savePair(userId,item.sessionId,item.eventType||'time_in',res.data,item.capturedAt,'accepted');
        await updateQueue(userId, (q) => q.filter((i) => i.clientId !== item.clientId));
        if (item.sessionId !== undefined && item.eventType!=='time_out') {
          attendanceCache.markCheckedIn(item.sessionId, userId).catch?.(() => {});
        }
        out.flushed++;
      } else {
        await markRejected(userId, item.clientId, res?.message || "Face did not match on the server.");
        out.rejected++;
      }
    } catch (err: any) {
      const status = err?.response?.status;
      if (isNetworkError(err) || status === 401 || err?.response?.data?.code==='PASSWORD_CHANGE_REQUIRED' || status === 429 || status >= 500) break; // retry later without losing captured attendance
      await markRejected(userId, item.clientId, err?.response?.data?.message || "Rejected by server.");
      out.rejected++;
    }
  }
  return out;
}

const markRejected = async (userId: UserId, clientId: string, reason: string) => {
  const item=(await getQueue(userId)).find(i=>i.clientId===clientId);if(item?.sessionId!=null)await savePair(userId,item.sessionId,item.eventType||'time_in',{},item.capturedAt,'rejected');
  return updateQueue(userId, (q) =>
    q.map((i) => (i.clientId === clientId ? { ...i, status: "rejected", reason } : i)),
  );
};

// ---------- lifecycle ----------
export function startFaceSync(userId: UserId, onSynced?: (r: SyncReport) => void) {
  let timer: ReturnType<typeof setTimeout> | null = null;
  const schedule = () => {
    if (timer) clearTimeout(timer);
    timer = setTimeout(async () => {
      const r = await syncFaceData(userId).catch(() => null);
      if (r && (r.flushed || r.rejected || r.uploadedRegistration || r.registrationRejected)) onSynced?.(r);
    }, 1500);
  };

  const unsubNet = NetInfo.addEventListener((s) => {
    if (s.isConnected && s.isInternetReachable !== false) schedule();
  });
  const appSub = AppState.addEventListener("change", (st) => st === "active" && schedule());
  const interval = setInterval(schedule, 2 * 60 * 1000); // retry after server/429 errors
  schedule();

  return () => {
    if (timer) clearTimeout(timer);
    clearInterval(interval);
    unsubNet();
    appSub.remove();
  };
}

// ---------- UI hook ----------
export function useFaceOfflineState(userId?: UserId) {
  const [state, setState] = useState({
    pending: 0,
    rejected: 0,
    hasTemplate: false,
    serverHasFace: null as boolean | null,
  });

  useEffect(() => {
    if (userId === undefined || userId === null) return;
    let alive = true;
    const load = async () => {
      const [q, tpl, meta] = await Promise.all([
        getQueue(userId),
        loadTemplate(userId),
        getMeta(userId),
      ]);
      if (!alive) return;
      setState({
        pending: q.filter((i) => i.status === "pending").length,
        rejected: q.filter((i) => i.status === "rejected").length,
        hasTemplate: !!tpl,
        serverHasFace: meta.serverHasFace,
      });
    };
    load();
    const unsub = subscribeFaceState(load);
    return () => {
      alive = false;
      unsub();
    };
  }, [userId]);

  return state;
}

/** True while a queued (not yet synced) check-in exists for this session. */
export function useHasPendingCheckIn(userId?: UserId, sessionId?: UserId | null) {
  const [pending, setPending] = useState(false);
  useEffect(() => {
    if (userId == null || sessionId == null) {
      setPending(false);
      return;
    }
    let alive = true;
    const load = async () => {
      const q = await getQueue(userId);
      if (alive) {
        setPending(
          q.some((i) => i.status === "pending" && i.eventType!=="time_out" && String(i.sessionId) === String(sessionId)),
        );
      }
    };
    load();
    const unsub = subscribeFaceState(load);
    return () => {
      alive = false;
      unsub();
    };
  }, [userId, sessionId]);
  return pending;
}
