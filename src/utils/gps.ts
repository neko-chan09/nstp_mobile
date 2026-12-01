import * as Location from "expo-location";

export type GPSFailureReason = "permission_denied" | "timeout" | "low_accuracy" | "unavailable" | "mocked";
export class GPSFailure extends Error {
  constructor(public reason: GPSFailureReason, public accuracy?: number) { super(reason); }
}
export function usableGPSFix(fix: Location.LocationObject, maxAge = 15000, now = Date.now()): boolean {
  const c = fix?.coords;
  return !!c && fix.mocked !== true && Number.isFinite(fix.timestamp) && fix.timestamp <= now + 2000 && now - fix.timestamp <= maxAge &&
    Number.isFinite(c.latitude) && Math.abs(c.latitude) <= 90 && Number.isFinite(c.longitude) && Math.abs(c.longitude) <= 180 &&
    c.accuracy != null && Number.isFinite(c.accuracy) && c.accuracy >= 0;
}
export function gpsLimits(radius?: number, target = 10, maximum = 25) {
  const max = Number.isFinite(radius) && radius! > 0 ? Math.min(maximum, radius! / 2) : maximum;
  return {target: Math.min(target, max), maximum: max};
}
/** Fresh samples only. Timeout includes native watcher setup; late subscriptions are removed. */
export async function acquireGPS(opts: {targetAccuracy?: number; maxAcceptable?: number; timeoutMs?: number; geofenceRadius?: number} = {}): Promise<Location.LocationObject> {
  const permission = await Location.requestForegroundPermissionsAsync();
  if (permission.status !== "granted") throw new GPSFailure("permission_denied");
  if (!(await Location.hasServicesEnabledAsync())) throw new GPSFailure("unavailable");
  const limits = gpsLimits(opts.geofenceRadius, opts.targetAccuracy ?? 10, opts.maxAcceptable ?? 25);
  const timeout = Math.max(1000, Math.min(opts.timeoutMs ?? 20000, 30000));
  return new Promise((resolve, reject) => {
    let best: Location.LocationObject | null = null;
    let subscription: Location.LocationSubscription | null = null;
    let done = false;
    const finish = (error?: GPSFailure) => {
      if (done) return;
      done = true; clearTimeout(timer); subscription?.remove();
      if (error) { reject(error); return; }
      if (best && usableGPSFix(best) && best.coords.accuracy! <= limits.maximum) resolve(best);
      else reject(new GPSFailure(best ? "low_accuracy" : "timeout", best?.coords.accuracy ?? undefined));
    };
    const timer = setTimeout(() => finish(), timeout);
    Location.watchPositionAsync({accuracy: Location.Accuracy.Highest, timeInterval:1000, distanceInterval:0, mayShowUserSettingsDialog:true}, fix => {
      if (done) return;
      if (fix.mocked) { finish(new GPSFailure("mocked")); return; }
      if (!usableGPSFix(fix)) return;
      if (!best || !usableGPSFix(best) || fix.coords.accuracy! < best.coords.accuracy!) best=fix;
      if (fix.coords.accuracy! <= limits.target) { best=fix; finish(); }
    }, () => finish(new GPSFailure("unavailable"))).then(s => { if(done) s.remove(); else subscription=s; }).catch(() => finish(new GPSFailure("unavailable")));
  });
}
