import {FACE_PIPELINE_VERSION} from '../../ml/facePipeline';
import {cachedIdentityVerification,clearIdentityVerificationCache} from '../../api/identity';
import {assessFaceTemplateReadiness, type FaceReadiness} from './faceReadiness';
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
import { decodeEmbedding, normalize, FACE_ATTENDANCE_POLICY } from "../../ml/faceMatch";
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
async function sameAccount(userId: UserId, token: string) {
  const current = await getAuthSnapshot();
  return current?.userId === String(userId) && current.token === token;
}

// ---------- server calls ----------
export async function fetchServerFaceStatus(config?: AxiosRequestConfig): Promise<boolean> {
  const res = await api.get("/student/face-status", { timeout: 6000, ...config });
  if (res.data?.data?.needs_review) throw Object.assign(new Error('Your older face registration needs an office review and a supervised new scan.'), {response:{status:409,data:{code:'FACE_PIPELINE_REVIEW_REQUIRED'}}});
  return !!res.data?.data?.has_face;
}

// NEW endpoint (see backend notes): returns the student's OWN stored embeddings.
async function fetchServerTemplate(config?: AxiosRequestConfig): Promise<Poses | null> {
    const res = await api.get("/student/face-template", { timeout: 10000, ...config });
    if(res.data?.pipeline_version!==FACE_PIPELINE_VERSION)throw Object.assign(new Error('Your face registration needs an office review before offline use.'), {response:{status:409,data:{code:'FACE_PIPELINE_REVIEW_REQUIRED'}}});
    const d = res.data?.data;
    if (!['front', 'left', 'right'].every(pose => Array.isArray(d?.[pose]) && d[pose].length === 192 && d[pose].every((value: unknown) => typeof value === 'number' && Number.isFinite(value)))) throw Object.assign(new Error('The registered face is incomplete. Ask the office to review it.'), {response:{status:409,data:{code:'FACE_TEMPLATE_REVIEW_REQUIRED'}}});
    try { return {
      front: normalize(Float32Array.from(d.front)),
      left: normalize(Float32Array.from(d.left)),
      right: normalize(Float32Array.from(d.right)),
    }; } catch { throw Object.assign(new Error('The registered face template is invalid. Ask the office to review it.'), {response:{status:409,data:{code:'FACE_TEMPLATE_REVIEW_REQUIRED'}}}); }
}

// ---------- registration ----------
export type RegistrationState = "registered" | "pending" | "none";

/** Server answer wins when online; cached answer is used only when offline. */
export async function resolveRegistrationState(
  userId: UserId,
): Promise<RegistrationState> {
  const readiness = await ensureFaceReady(userId);
  if (readiness.ready) return 'registered';
  return (await loadTemplate(userId))?.source === "local" ? "pending" : "none";
}

/** Await server confirmation and the OWN-account template before claiming offline readiness. */
export async function ensureFaceReady(userId: UserId): Promise<FaceReadiness> {
  const auth = await getAuthSnapshot();
  if (!auth || auth.userId !== String(userId)) return {ready:false,code:'ACCOUNT_CHANGED',message:'Sign in again on the correct account.'};
  if (await isOnline()) {
    const report = await syncFaceData(userId);
    if (!(await sameAccount(userId, auth.token))) return {ready:false,code:'ACCOUNT_CHANGED',message:'Account changed. Refresh on the correct account.'};
    if (report.readiness) return report.readiness;
  }
  const active = await getAuthSnapshot();
  if (!active || active.userId !== auth.userId || active.token !== auth.token) return {ready:false,code:'ACCOUNT_CHANGED',message:'Account changed. Refresh on the correct account.'};
  return assessFaceTemplateReadiness(await loadTemplate(userId));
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
      const current = await getAuthSnapshot();
      if (!current || current.userId !== auth.userId || current.token !== auth.token) throw Object.assign(new Error('Account changed. Return to the correct account.'),{response:{status:409,data:{code:'ACCOUNT_CHANGED'}}});
      await saveTemplate(userId, "server", poses);
      await setMeta(userId, { serverHasFace: true, checkedAt: Date.now() });
      return "uploaded";
    } catch (err) {
      if((err as any)?.response?.data?.code==='IDENTITY_APPROVAL_REQUIRED')await clearIdentityVerificationCache(userId);
      if (!isNetworkError(err)) throw err;
    }
  }
  if (!(await sameAccount(userId, auth.token))) throw new Error('Account changed. Return to the correct account before registering.');
  const meta = await getMeta(userId);
  if (meta.serverHasFace === true) return "already_registered";
  if((await cachedIdentityVerification(userId))?.status!=='approved')throw Object.assign(new Error('Your assigned faculty must approve your identity before face registration.'),{response:{status:403,data:{code:'IDENTITY_APPROVAL_REQUIRED',message:'Connect online and request identity approval from your assigned faculty before scanning.'}}});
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
  readiness?: FaceReadiness;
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
  } catch (err: any) {
    if (!(await sameAccount(userId, auth.token))) return report;
    if (['FACE_PIPELINE_REVIEW_REQUIRED','FACE_TEMPLATE_REVIEW_REQUIRED'].includes(err?.response?.data?.code)) {
      // An explicit server revocation wins over a previously cached template.
      const existing = await loadTemplate(userId);
      if (existing?.source === 'server') await clearTemplate(userId);
      report.readiness = {ready:false,code:'FACE_REVIEW_REQUIRED',message:err.message};
    } else report.readiness = assessFaceTemplateReadiness(await loadTemplate(userId));
    return report;
  }
  if (!(await sameAccount(userId, auth.token))) return report;
  await setMeta(userId, { serverHasFace: has, checkedAt: Date.now() });

  const local = await loadTemplate(userId);

  if (has) {
    // Server already has a face -> it wins. Drop any offline-only registration.
    if (local?.source === "local") report.discardedLocal = true;
    try { await refreshTemplateFromServer(userId, local?.source === "server" ? local : null, authConfig); }
    catch (err: any) {
      const cached = assessFaceTemplateReadiness(await loadTemplate(userId));
      report.readiness = err?.response?.status === 409 || err?.response?.status === 404
        ? {ready:false,code:'FACE_REVIEW_REQUIRED',message:err.message || 'The registered face needs an office review.'}
        : cached.ready ? cached : {ready:false,code:'TEMPLATE_DOWNLOAD_FAILED',message:'Your face is registered, but its offline copy could not be downloaded. Connect online and refresh offline setup.'};
      return report;
    }
  } else if (local?.source === "local") {
    // Registered offline and the server still has nothing -> upload it.
    try {
      await faceApi.registerEmbeddings(local.poses, authConfig);
      if (!(await sameAccount(userId, auth.token))) return report;
      await saveTemplate(userId, "server", local.poses);
      await setMeta(userId, { serverHasFace: true, checkedAt: Date.now() });
      report.uploadedRegistration = true;
      has = true;
    } catch (err: any) {
      if (!(await sameAccount(userId, auth.token))) return report;
      if(err?.response?.data?.code==='IDENTITY_APPROVAL_REQUIRED'){
        await clearIdentityVerificationCache(userId);
        report.readiness={ready:false,code:'FACE_REVIEW_REQUIRED',message:err.response.data.message||'Your assigned faculty must approve your identity. Your pending face scans are saved for a later retry.'};
        notifyFaceState();
        return report;
      }
      if(err?.response?.data?.code==='FACE_NOT_MATCHED'){
        report.registrationRejected=err.response.data.message||'This face does not match the registration on this account.';
        report.discardedLocal=true;report.serverHasFace=true;
        await setMeta(userId,{serverHasFace:true,checkedAt:Date.now()});
        await refreshTemplateFromServer(userId,null,authConfig);
        return report; // Do not turn a registration mismatch into a successful sync.
      }
      if(['FACE_PIPELINE_REVIEW_REQUIRED','FACE_TEMPLATE_REVIEW_REQUIRED'].includes(err?.response?.data?.code)){report.registrationRejected=err.response.data.message;report.readiness={ready:false,code:'FACE_REVIEW_REQUIRED',message:report.registrationRejected||'The office must review older face registrations before this pending registration can finish.'};return report;}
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
  if (!(await sameAccount(userId, auth.token))) return {...report,ok:false,readiness:{ready:false,code:'ACCOUNT_CHANGED',message:'Account changed. Refresh on the correct account.'}};
  report.readiness = assessFaceTemplateReadiness(await loadTemplate(userId));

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
  try {
    const fresh = await fetchServerTemplate(config);
    const current = await getAuthSnapshot();
    if (!current || current.userId !== String(userId) || config?.headers?.Authorization !== `Bearer ${current.token}`) throw new Error('Account changed. Refresh on the correct account.');
    if (fresh) await saveTemplate(userId, "server", fresh);
  } catch (err: any) {
    if (err?.response?.status === 404 || ['FACE_PIPELINE_REVIEW_REQUIRED','FACE_TEMPLATE_REVIEW_REQUIRED'].includes(err?.response?.data?.code)) await clearTemplate(userId);
    throw err;
  }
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
      if(res?.match===true&&(res.verified!==true||res.verification_policy!==FACE_ATTENDANCE_POLICY))break; // preserve pending captures until the server is updated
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
    offlineReady: false,
    readinessMessage: 'Checking the face saved on this phone.',
    serverHasFace: null as boolean | null,
  });

  useEffect(() => {
    if (userId === undefined || userId === null) return;
    let alive = true;
    setState({pending:0,rejected:0,hasTemplate:false,offlineReady:false,readinessMessage:'Checking the face saved on this phone.',serverHasFace:null});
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
        offlineReady: assessFaceTemplateReadiness(tpl).ready,
        readinessMessage: assessFaceTemplateReadiness(tpl).message,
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
