(()=>{
 const widget=document.createElement('aside');
 widget.id='assistantBox';
 widget.innerHTML=`
 <button id="askAI" aria-expanded="false" aria-controls="chatPanel">✦ Ask AI</button>
 <div id="chatPanel" hidden>
 <div class="chatHead"><strong>✦ Waste assistant</strong><button id="clearChat">Clear</button><button id="hideChat" aria-label="Close chat">×</button></div>
 <div id="chatLog" role="log" aria-live="polite"></div>
 <button id="exampleChat" class="secondary"></button>
 <form id="chatForm">
 <small id="chatInfo"></small>
 <div id="chatError" role="alert"></div>
 <div class="chatRow"><textarea aria-label="Your question" id="question" rows="2" maxlength="1500" placeholder="Ask about your item…" required></textarea><button id="sendChat">Send</button></div>
 </form></div>`;
 document.body.append(widget);
 const panel=$('chatPanel'), log=$('chatLog'), input=$('question'),send=$('sendChat');
 let turns=[],controller;
 function bubble(text,role){
  const node=document.createElement('div');
  node.className='talk '+role;node.textContent=text;log.append(node);
  log.scrollTop=log.scrollHeight;
 }
 function reset(){
  controller?.abort();controller=null;turns=[];log.replaceChildren();
  send.disabled=input.disabled=false;send.textContent='Send';input.value='';$('chatError').textContent='';
  bubble(last?'Ask me about this inspection, its scores or next steps.':'Ask me about waste sorting, or analyze an item for a tailored answer.','assistant');
  $('exampleChat').textContent=last?'Which part is damaged and how could I reuse this item?':'How do I take better photos?';
  $('chatInfo').textContent='Gemini receives chat text'+(last?' and the current result summary':'')+'. Follow-up messages use text only. Never paste API keys here.';
 }
 reset();window.addEventListener('inspectionreset',reset);
 function toggle(open){
  panel.hidden=!open;$('askAI').hidden=open;$('askAI').setAttribute('aria-expanded',String(open));
  if(open){input.focus();log.scrollTop=log.scrollHeight;}
  else $('askAI').focus();
 }
 $('askAI').onclick=()=>toggle(true);$('hideChat').onclick=()=>toggle(false);
 widget.onkeydown=e=>{if(e.key==='Escape')toggle(false)};
 $('clearChat').onclick=reset;
 $('exampleChat').onclick=()=>{if(!send.disabled){input.value=$('exampleChat').textContent;input.focus()}};
 input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('chatForm').requestSubmit()}};
 $('chatForm').onsubmit=async e=>{
  e.preventDefault();
  const message=input.value.trim();
  if(!message||send.disabled)return;
  if(/AIza[\w-]{20,}/.test(message)){$('chatError').textContent='Enter your key in api_keys.env only.';return}
  const p=last?.prediction,c=last?.condition;
  const analysis=p?{category:p.category,closest:p.top_candidate||p.category,score:p.confidence,
    inspection:c?.inspection||null,condition:c?.overall||'unknown',restricted:c?.hazard!==false,hazard_alert:!!p.hazard_screen?.flagged}:null;
  const req=controller=new AbortController();
  send.disabled=input.disabled=true;send.textContent='…';$('chatError').textContent='';
  bubble(message,'user');input.value='';
  try{
   const payload=JSON.stringify({message,analysis,history:turns.slice(-10)});
   const selectedViews=views.filter(v=>selected[v]);
   const sharePhotos=$('inspectPhotos')?.checked && selectedViews.length>0;
   let r;
   if(sharePhotos){
    const form=new FormData();
    form.append('payload',payload);
    form.append('views',JSON.stringify(selectedViews));
    form.append('share_photos','true');
    for(const view of selectedViews)form.append('files',selected[view]);
    r=await fetch('/api/chat/photos',{method:'POST',body:form,signal:req.signal});
   }else{
    r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:payload,signal:req.signal});
   }
   const d=await r.json();if(controller!==req)return;
   if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:'Check the chat settings.');
   turns.push({role:'user',text:message},{role:'assistant',text:d.reply});
   bubble(d.reply,'assistant');
  }catch(err){
   if(controller!==req)return;
   log.lastChild.remove();input.value=message;
   $('chatError').textContent=err instanceof TypeError?'Check the Waste Studio server connection.':err.message;
  }finally{
   if(controller===req){send.disabled=input.disabled=false;send.textContent='Send';controller=null;if(!panel.hidden)input.focus()}
  }
 };
})();
