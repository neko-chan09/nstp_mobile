import type {FaceObservation} from './faceLiveness';
import type {FacePose} from '../types/face';
export const REGISTRATION_HOLD_MS = 1800;
/** Keep the same face and pose throughout three independent quality captures. */
export class RegistrationHold {
  private since=0; private last=0; private identity:number|undefined; private pose:FacePose|null=null;
  private lastGood=0; private paused=false; private valid=false;
  epoch=0;
  elapsed(now:number){return this.pose!==null&&Number.isFinite(now)&&now>=this.since?now-this.since:0}
  reset(){this.since=0;this.last=0;this.identity=undefined;this.pose=null;this.lastGood=0;this.paused=false;this.valid=false;this.epoch++}
  permits(trackingId:number|undefined,now:number,complete=false){
    return this.valid&&this.pose!==null&&trackingId===this.identity&&now>=this.last&&now-this.last<=750&&now-this.since>=(complete?REGISTRATION_HOLD_MS:350);
  }
  observe(o:FaceObservation, target:FacePose|null){
    const yaw=o.yaw;
    const correct=target==='front'?yaw>=-15&&yaw<=15:target==='left'?yaw>=25&&yaw<=60:target==='right'?yaw>=-60&&yaw<=-25:false;
    if(!Number.isFinite(o.at)||o.at<=this.last)return {ready:false,sampling:false,prompt:'Hold still while we check your face'};
    const prompt=o.count>1?'Just you in the frame, please':!o.centered?(o.guidance||'Move your face into the oval'):target==='left'?'Slowly turn your face to your left':target==='right'?'Slowly turn your face to your right':'Look straight at the camera';
    if(o.count!==1||!Number.isFinite(o.trackingId)||!Number.isFinite(yaw)){
      this.reset();return {ready:false,sampling:false,prompt};
    }
    if(!o.centered||!correct){
      // A tiny same-track positioning wobble pauses; it never grants capture permission.
      if(this.pose===target&&this.identity===o.trackingId&&o.at-this.lastGood<=250){
        this.paused=true;this.valid=false;this.last=o.at;
        return {ready:false,sampling:false,prompt};
      }
      this.reset();return {ready:false,sampling:false,prompt};
    }
    if(this.pose!==target||this.identity!==o.trackingId||o.at-this.last>750){this.since=o.at;this.pose=target;this.identity=o.trackingId;this.epoch++}
    else if(this.paused){
      if(o.at-this.lastGood>250){this.since=o.at;this.epoch++}
      else this.since+=o.at-this.lastGood;
    }
    this.paused=false;this.valid=true;this.lastGood=o.at;
    this.last=o.at;
    const elapsed=o.at-this.since;
    return {ready:elapsed>=REGISTRATION_HOLD_MS,sampling:elapsed>=350,prompt:elapsed>=REGISTRATION_HOLD_MS?'Checking the last face sample. Hold still':`Hold still… ${Math.max(1,Math.ceil((REGISTRATION_HOLD_MS-elapsed)/1000))}`};
  }
}
