export const FACE_PIPELINE_VERSION = 'aligned-v2';
/** Detector coordinates are upright, unmirrored (autoMode=false). Resizer uses contain. */
export function faceOutputGeometry(width:number,height:number,orientation:string,mirrored:boolean) {
 'worklet';
 if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0)throw new Error('Invalid face coordinate dimensions');
 const scale=Math.min(320/width,240/height);
 return {scale,offsetX:(320-width*scale)/2,offsetY:(240-height*scale)/2,width,height,
  flipX:mirrored&&(orientation==='up'||orientation==='down'),flipY:mirrored&&(orientation==='left'||orientation==='right')};
}
export function faceInGuide(box:{x:number;y:number;width:number;height:number},width:number,height:number):boolean {
 'worklet';
 const nx=(box.x+box.width/2)/width,ny=(box.y+box.height/2)/height;
 return Number.isFinite(nx)&&Number.isFinite(ny)&&Math.pow((nx-.5)/.38,2)+Math.pow((ny-.5)/.42,2)<=1&&box.width/width>=.18&&box.height/height>=.18;
}
/** Preserve aspect ratio, level the eye line, and undo native output mirroring. */
export function alignedFaceCrop(buffer:Uint8Array,box:{x:number;y:number;width:number;height:number},width:number,height:number,orientation:string,mirrored:boolean,eyes?:{left?:{x:number;y:number};right?:{x:number;y:number}}):Uint8Array {
 'worklet';
 if(buffer.length!==320*240*3||box.width<=0||box.height<=0)throw new Error('Invalid face crop');
 const g=faceOutputGeometry(width,height,orientation,mirrored),out=new Uint8Array(112*112*3);
 let angle=0;
 if(eyes?.left&&eyes?.right){const a=eyes.left.x<eyes.right.x?eyes.left:eyes.right,b=eyes.left.x<eyes.right.x?eyes.right:eyes.left;angle=Math.atan2(b.y-a.y,b.x-a.x);if(!Number.isFinite(angle)||Math.abs(angle)>Math.PI/6)throw new Error('Keep your head upright');}
 const cx=box.x+box.width/2,cy=box.y+box.height/2,side=Math.max(box.width,box.height)*1.2,cos=Math.cos(angle),sin=Math.sin(angle);
 for(let y=0;y<112;y++)for(let x=0;x<112;x++){
  const dx=((x+.5)/112-.5)*side,dy=((y+.5)/112-.5)*side;
  let ux=cx+dx*cos-dy*sin,uy=cy+dx*sin+dy*cos;
  if(ux<0||uy<0||ux>=width||uy>=height)throw new Error('Move your whole face inside the guide');
  if(g.flipX)ux=width-ux;if(g.flipY)uy=height-uy;
  const px=Math.max(0,Math.min(319,ux*g.scale+g.offsetX-.5)),py=Math.max(0,Math.min(239,uy*g.scale+g.offsetY-.5));
  const x0=Math.floor(px),y0=Math.floor(py),x1=Math.min(319,x0+1),y1=Math.min(239,y0+1),wx=px-x0,wy=py-y0;
  for(let c=0;c<3;c++){const top=buffer[(y0*320+x0)*3+c]*(1-wx)+buffer[(y0*320+x1)*3+c]*wx,bot=buffer[(y1*320+x0)*3+c]*(1-wx)+buffer[(y1*320+x1)*3+c]*wx;out[(y*112+x)*3+c]=Math.round(top*(1-wy)+bot*wy);}
 }
 return out;
}

/** iOS detector returns raw-buffer coordinates; Android returns ML Kit upright coordinates. */
export function uprightDetection(box:{x:number;y:number;width:number;height:number},landmarks:{LEFT_EYE?:{x:number;y:number};RIGHT_EYE?:{x:number;y:number}}|undefined,width:number,height:number,orientation:string,rawCoordinates:boolean) {
 'worklet';
 const rotate=(p:{x:number;y:number})=>{if(!rawCoordinates||orientation==='up')return p;if(orientation==='right')return {x:height-p.y,y:p.x};if(orientation==='down')return {x:width-p.x,y:height-p.y};return {x:p.y,y:width-p.x};};
 const corners=[rotate({x:box.x,y:box.y}),rotate({x:box.x+box.width,y:box.y}),rotate({x:box.x,y:box.y+box.height}),rotate({x:box.x+box.width,y:box.y+box.height})];
 const xs=corners.map(p=>p.x),ys=corners.map(p=>p.y),x=Math.min(...xs),y=Math.min(...ys),sideways=rawCoordinates&&(orientation==='right'||orientation==='left');
 return {box:{x,y,width:Math.max(...xs)-x,height:Math.max(...ys)-y},width:sideways?height:width,height:sideways?width:height,eyes:{left:landmarks?.LEFT_EYE?rotate(landmarks.LEFT_EYE):undefined,right:landmarks?.RIGHT_EYE?rotate(landmarks.RIGHT_EYE):undefined}};
}
