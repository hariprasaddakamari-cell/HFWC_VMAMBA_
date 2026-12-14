(() => {
  const modal=$('cameraDialog'), feed=$('feed'), angle=$('captureAngle');
  const snap=$('snap'), flip=$('flip'), status=$('camStatus'), note=$('camNote');
  let generation=0, facing='environment', device='';
  function refresh(){
    const current=angle.value;
    angle.replaceChildren(...views.map(v=>new Option(v+(selected[v]?' · saved':''),v)));
    angle.value=current || 'front';
    snap.textContent=selected[angle.value]?'Retake '+angle.value:'Capture '+angle.value;
  }
  function stop(){
    generation++;
    feed.srcObject?.getTracks().forEach(t=>t.stop());
    feed.srcObject=null;
    snap.disabled=flip.disabled=true;
    angle.disabled=false;
  }
  function close(){
    stop();
    if(modal.open)modal.close();
  }
  async function start(id){
    stop();
    const token=generation;
    status.textContent='Waiting for camera access…';
    if(!navigator.mediaDevices?.getUserMedia){
      status.textContent='Open on localhost or HTTPS, or use the photo upload option.';
      return;
    }
    try {
      const stream=await navigator.mediaDevices.getUserMedia({
        audio:false,video:{width:{ideal:1280},height:{ideal:960},
          ...(id?{deviceId:{exact:id}}:{facingMode:{ideal:facing}})}
      });
      if(token!==generation || !modal.open){stream.getTracks().forEach(t=>t.stop());return;}
      feed.srcObject=stream;
      const track=stream.getVideoTracks()[0];
      device=track.getSettings().deviceId;
      track.onended=()=>{if(token===generation){stop();status.textContent='Camera disconnected. Close and reopen to retry.';}};
      await feed.play();
      if(token!==generation)return;
      status.textContent='Frame the item and choose an angle.';
      snap.disabled=false;
      const inputs=await navigator.mediaDevices.enumerateDevices().catch(()=>[]);
      if(token!==generation)return;
      const cameras=inputs.filter(d=>d.kind==='videoinput');
      flip.disabled=cameras.length<2;
      flip.onclick=()=>{
        facing=facing==='environment'?'user':'environment';
        start(cameras[(cameras.findIndex(c=>c.deviceId===device)+1)%cameras.length].deviceId);
      };
    }catch(e){
      if(token!==generation)return;
      stop();
      status.textContent=e.name==='NotAllowedError'?'Camera access denied. Allow access in your browser or upload a photo.':'Camera unavailable. Check the device and close other camera apps, or upload a photo.';
    }
  }
  $('openCamera').onclick=()=>{
    if($('analyze').disabled)return;
    note.textContent='';
    refresh();angle.value=views.find(v=>!selected[v])||'front';refresh();
    modal.showModal();start();
  };
  angle.onchange=refresh;
  $('closeCamera').onclick=close;
  modal.oncancel=close;
  window.addEventListener('pagehide',close);
  document.addEventListener('visibilitychange',()=>{if(document.hidden && modal.open)close();});
  snap.onclick=()=>{
    const v=angle.value,token=generation;
    if(!feed.videoWidth || feed.readyState<2){note.textContent='Wait for the preview, then try again.';return;}
    const canvas=document.createElement('canvas');
    const scale=Math.min(1,1600/Math.max(feed.videoWidth,feed.videoHeight));
    canvas.width=Math.round(feed.videoWidth*scale);canvas.height=Math.round(feed.videoHeight*scale);
    canvas.getContext('2d').drawImage(feed,0,0,canvas.width,canvas.height);
    snap.disabled=angle.disabled=true;
    canvas.toBlob(blob=>{
      if(token!==generation)return;
      snap.disabled=angle.disabled=false;
      if(!blob){note.textContent='Could not save. Please try again.';return;}
      setPhoto[v](new File([blob],v+'.jpg',{type:'image/jpeg'}));
      const next=views.find(side=>!selected[side]);
      angle.value=next||v;
      refresh();
      note.textContent='Saved '+v+' · '+Object.keys(selected).length+'/6. '+(next?'Next angle: '+next+'.':'All views captured.');
    },'image/jpeg',.94);
  };
})();
