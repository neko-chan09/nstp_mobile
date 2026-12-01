import type {FaceObservation} from './faceLiveness';
import type {FacePose} from '../types/face';
/** Collect quality samples during one uninterrupted three-second pose hold. */
export class RegistrationHold {
  private since=0; private last=0; private identity:number|undefined; private pose:FacePose|null=null;
  epoch=0;
  reset(){this.since=0;this.last=0;this.identity=undefined;this.pose=null;this.epoch++}
  permits(trackingId:number|undefined,now:number,complete=false){
    return this.pose!==null&&trackingId===this.identity&&now>=this.last&&now-this.last<=750&&now-this.since>=(complete?3000:350);
  }
  observe(o:FaceObservation, target:FacePose|null){
    const yaw=o.yaw;
    const correct=target==='front'?yaw>=-15&&yaw<=15:target==='left'?yaw>=25&&yaw<=60:target==='right'?yaw>=-60&&yaw<=-25:false;
    if(!Number.isFinite(o.at)||o.at<=this.last)return {ready:false,sampling:false,prompt:'Hold still while we check your face'};
    if(o.count!==1||!o.centered||!Number.isFinite(o.trackingId)||!Number.isFinite(yaw)||!correct){
      this.reset();return {ready:false,sampling:false,prompt:o.count>1?'Just you in the frame, please':!o.centered?'Move your face into the oval':target==='left'?'Slowly turn your face to your left':target==='right'?'Slowly turn your face to your right':'Look straight at the camera'};
    }
    if(this.pose!==target||this.identity!==o.trackingId||o.at-this.last>750){this.since=o.at;this.pose=target;this.identity=o.trackingId;this.epoch++}
    this.last=o.at;
    const elapsed=o.at-this.since;
    return {ready:elapsed>=3000,sampling:elapsed>=350,prompt:elapsed>=3000?'Finishing your scan. Hold still':`Hold still… ${Math.min(3,Math.floor(elapsed/1000)+1)}`};
  }
}
