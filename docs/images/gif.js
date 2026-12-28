// Frames of a canvas to an animated GIF: one palette, a fine fixed pattern against bands, and only the pixels that change. Needs gifenc.js next to it: dist/gifenc.esm.js of the npm package gifenc (MIT).
import {GIFEncoder,quantize,applyPalette} from './gifenc.js'
const M=[0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5]
export async function make(ctx,W,H,times,draw,samples,near=0){ // near: a pixel stays as it is while its colour is wrong by no more than this; every row is put right each 12 frames

 const get=t=>{ctx.clearRect(0,0,W,H);draw(t);return ctx.getImageData(0,0,W,H).data}, some=[]
 for(const t of samples){const d=get(t);for(let i=0;i<d.length;i+=4*7)if(d[i+3]>250)some.push(d[i],d[i+1],d[i+2],255)}
 const pal=quantize(new Uint8Array(some),255,{format:'rgb565'});while(pal.length<255)pal.push([0,0,0]);const out=GIFEncoder();let last=null,wait=0,held=null,first=true
 const put=()=>{if(held){out.writeFrame(held,W,H,first?{palette:[...pal,[0,0,0]],delay:wait,transparent:true,transparentIndex:255,repeat:0,dispose:1}:{delay:wait,transparent:true,transparentIndex:255,dispose:1});first=false}}
 for(let f=0;f<times.length;f++){const[t,ms]=times[f],d=get(t),a=new Uint8Array(W*H);
  for(let i=0,p=0;p<W*H;p++,i+=4){a[p]=d[i+3]>127?1:0;const b=(M[(p/W&3)*4+(p%W&3)]-7.5)*.55;d[i]+=b;d[i+1]+=b;d[i+2]+=b;d[i+3]=255}
  const x=applyPalette(d,pal,'rgb565');let changed=0;if(near&&last)for(let p=0,i=0;p<W*H;p++,i+=4)if(x[p]!==last[p]&&((p/W|0)+f)%12){const q=pal[last[p]];if(Math.abs(d[i]-q[0])<=near&&Math.abs(d[i+1]-q[1])<=near&&Math.abs(d[i+2]-q[2])<=near)x[p]=last[p]}
  const y=new Uint8Array(W*H);
  for(let p=0;p<W*H;p++){if(!a[p]||last&&last[p]===x[p])y[p]=255;else{y[p]=x[p];changed++}}
  if(changed||!last){put();held=y;wait=ms}else wait+=ms;last=x}
 put();out.finish();const b=out.bytes();let s='';for(let i=0;i<b.length;i+=32768)s+=String.fromCharCode(...b.subarray(i,i+32768));
 document.body.innerHTML='<pre id="gif">GIF:'+btoa(s)+':END</pre>'}
