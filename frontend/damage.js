function renderDamage(condition){
 const host=$('damageReport');
 host.replaceChildren();
 const data=condition.inspection;
 if(!data)return;
 host.append(el('h2','Visible damage'),el('p','Gemini estimates visible defects on the photographed surfaces. Box sizes indicate locations.','muted'));
 for(const surface of data.surfaces){
   const card=el('article',undefined,'damageCard');
   card.append(el('h3',surface.view+' · '+surface.status));
   const frame=el('div',undefined,'damagePhoto');
   const image=el('img'); image.src=urls[surface.view];image.alt=surface.view+' inspection photo';
   frame.append(image);
   for(const [i,f] of surface.findings.entries()){
     if(f.box){
       const [y,x,b,r]=f.box;
       const marker=el('span',String(i+1),'damageBox');
       Object.assign(marker.style,{top:y/10+'%',left:x/10+'%',height:(b-y)/10+'%',width:(r-x)/10+'%'});
       frame.append(marker);
     }
   }
   card.append(frame,el('p',surface.observation));
   for(const [i,f] of surface.findings.entries()){
     card.append(el('strong',(i+1)+'. '+f.part+' · '+f.severity),el('p',f.evidence));
   }
   host.append(card);
 }
 host.append(el('h3','Reuse decision · '+data.decision),el('p',data.reason));
 if(data.method){
   const list=el('ol');for(const step of data.steps)list.append(el('li',step));
   host.append(el('strong',data.method),list);
 }
 host.append(el('p',data.precaution,'muted'));
}
