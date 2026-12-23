const map={neu:['중립','neutral','#C9B3FF','✦'],hap:['기쁨','happy','#FF8FCB','♡'],sad:['슬픔','sad','#7D9BFF','💧'],ang:['분노','angry','#FF5C93','💢'],fea:['공포','fearful','#8E7BFF','✧'],dis:['혐오','disgust','#55D69B','~'],sur:['놀람','surprised','#FFB020','⭐']};
const $=id=>document.getElementById(id);let active=false,started=0,history=[],last='neu',archive=[];try{archive=JSON.parse(localStorage.getItem('journal-final')||'[]')}catch{};
$('date').textContent=new Date().toLocaleDateString('ko-KR',{year:'numeric',month:'long',day:'numeric',weekday:'short'});
function render(e,status='result'){if(!map[e])return;last=e;let [name,img,color,symbol]=map[e];$('stage').className=e+(active?' active':'');catImage(img);$('emotion').textContent=active||status==='result'?name:'오늘은 어떤 하루였나요?';$('status').textContent=active?({thinking:'감정 분석 중',result:'마음을 살펴보고 있어요',listening:'이야기를 듣고 있어요'}[status]||'이야기를 듣고 있어요'):'VOICE JOURNAL';$('message').textContent=active?'편하게 이야기를 이어가 주세요.':'당신의 이야기를 들려주세요.';$('effects').replaceChildren();if(e!=='neu')for(let i=0;i<5;i++){let p=document.createElement('span');p.className='particle';p.textContent=symbol;p.style.left=(i%2?70+i*3:12+i*3)+'%';p.style.top=(15+i*15)+'%';p.style.animationDelay=(-i*.4)+'s';$('effects').append(p)}}
function add(e){render(e);if(active){history.push(e);timeline()}}function timeline(){$('timeline').replaceChildren();$('count').textContent=history.length+'개 구간';for(let e of history){let s=document.createElement('span');s.style.background=map[e][2];s.title=map[e][0];$('timeline').append(s)}}
function stats(target,items){target.replaceChildren();if(!items.length){target.textContent='아직 감정 구간이 없어요.';return}for(let [e,[name,img,color]] of Object.entries(map)){let n=items.filter(x=>x===e).length;if(!n)continue;let row=document.createElement('div');row.className='stat';let label=document.createElement('span');label.textContent=name;let bar=document.createElement('div');bar.className='bar';let fill=document.createElement('i');fill.style.width=n/items.length*100+'%';fill.style.background=color;bar.append(fill);let pct=document.createElement('small');pct.textContent=Math.round(n/items.length*100)+'%';row.append(label,bar,pct);target.append(row)}}
function representative(target,e){let box=document.createElement('div');box.className='representative';if(map[e]){let img=document.createElement('img');img.src='/static/images/'+map[e][1]+'.png';img.alt=map[e][0]+' 고양이';let label=document.createElement('strong');label.textContent='대표 감정 · '+map[e][0];box.style.background=map[e][2]+'33';box.append(img,label)}else{box.textContent='대표 감정 없음'}target.prepend(box)}
function archives(){$('archive').replaceChildren();if(!archive.length)$('archive').textContent='아직 저장된 일기가 없어요.';for(let a of archive){let d=document.createElement('details');d.className='entry';let s=document.createElement('summary');s.textContent=a.date+' · '+a.seconds+'초 · '+(map[a.dominant]?'대표 감정: '+map[a.dominant][0]:'감정 기록');let b=document.createElement('div');stats(b,a.history);representative(b,a.dominant);d.append(s,b);$('archive').append(d)}}
async function post(path,data={}){let r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});if(!r.ok)throw Error('서버 오류')}
let busy=false,connected=false,session=null,finished=new Set(archive.map(a=>a.id));
const mic=$('record').innerHTML, stopIcon='<svg viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="3"/></svg>';
function showProfile(p){
 const done=p.status==='done' && p.ok!==false;
 document.body.classList.toggle('onboarding',!done);
 $('profile').hidden=done;
 if(done)return;
 $('record').disabled=true;
 const running=p.status==='active';
 $('profileProgress').textContent=`${p.step||0} / ${p.total||7} 문장`;
 $('profileBar').max=p.total||7;
 $('profileBar').value=p.step||0;
 $('profileEmotion').textContent=running&&map[p.emotion]?map[p.emotion][0]+' 감정으로 읽어 주세요':p.ok===false?'음성 등록 실패':'음성 등록 준비 중';
 $('profileText').textContent=running?(p.text||'문장을 준비하고 있어요.'):p.ok===false?'7가지 음성 등록을 완료하지 못했어요.':'UNO Q 장비 연결을 기다리고 있어요.';
 $('profileFeedback').textContent=!connected?'장비 연결을 확인해 주세요.':p.ok===false?'UNO Q 앱을 다시 실행해 주세요.':running?(p.heard?(p.heard.ok?'녹음 완료 · 다음 문장 준비 중':'다시 읽어 주세요.'):(p.retry?'다시 읽어 주세요.':'잠시 후 문장을 소리 내어 읽어 주세요.')):'음성 등록 상태를 확인하고 있어요.';
}
async function poll(){if(busy)return;busy=true;try{let r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error();let s=await r.json();connected=s.connected;session=s;active=!['idle','done'].includes(s.status);started=s.started*1000;history=s.history.map((h,i)=>s.review?.status==='saved'?(s.review.items[i]?.emotion||h.emotion):h.emotion);if(s.review?.status==='saved'&&history.length){let totals={};history.forEach((e,i)=>totals[e]=(totals[e]||0)+(s.history[i].duration||1));s.dominant=Object.keys(totals).sort((a,b)=>totals[b]-totals[a])[0];}timeline();if(last!==s.emotion||$('stage').classList.contains('active')!==active)render(s.emotion,s.status);$('connection').textContent=connected?'장비 연결됨':'장비 연결 대기 중';$('record').disabled=!connected&&!active||s.status==='stopping';$('record').innerHTML=active?stopIcon:mic;$('record').setAttribute('aria-label',active?'기록 종료':'기록 시작');$('status').textContent=({idle:'VOICE JOURNAL',starting:'기록 준비 중',listening:'이야기를 듣고 있어요',thinking:'감정 분석 중',result:'마음을 살펴보고 있어요',stopping:'마지막 구간 분석 중',done:'기록 완료'})[s.status];if(active&&!connected)$('status').textContent='장비 연결 끊김 · 재연결 대기';$('message').textContent=active?'편하게 이야기를 이어가 주세요.':s.status==='done'?'오늘의 마음을 기록했어요.':'당신의 이야기를 들려주세요.';if(s.status==='idle')$('emotion').textContent='오늘은 어떤 하루였나요?';if(s.status==='done'){if(history.length&&s.review?.status==='saved'&&!finished.has(s.id)){archive.unshift({id:s.id,date:new Date(started).toLocaleString('ko-KR'),seconds:Math.round(s.ended-s.started),history:[...history],dominant:s.dominant});finished.add(s.id);try{localStorage.setItem('journal-final',JSON.stringify(archive))}catch{alert('브라우저 저장 실패')}archives()}$('summary').hidden=false;stats($('summary'),history);representative($('summary'),s.dominant);$('emotion').textContent=map[s.dominant]?'오늘의 대표 감정 · '+map[s.dominant][0]:'분석된 감정이 없어요'}else $('summary').hidden=true;if(!active)$('timer').textContent='기록 시작';showProfile(s.profile||{status:'waiting'});renderReview(s);}catch{connected=false;$('connection').textContent='웹 서버 연결 끊김';$('record').disabled=true}finally{busy=false}}
$('record').onclick=async()=>{if(busy)return;busy=true;try{await post(active?'/api/stop':'/api/start')}catch{$('message').textContent='요청 실패 · 장비 연결을 확인해 주세요.'}finally{busy=false;poll()}};setInterval(()=>{if(active){let s=Math.max(0,Math.floor((Date.now()-started)/1000));$('timer').textContent=`${String(Math.floor(s/60)).padStart(2,'0')}:${String(s%60).padStart(2,'0')} · 기록 중`}},250);setInterval(poll,700);archives();poll();

let reviewId=null, draft={}, reviewKey='', submitting=false;
function renderReview(s){
 const visible=s.status==='done'&&s.history.length>0;
 $('review').hidden=!visible;
 if(visible){
  if(reviewId!==s.id){reviewId=s.id;draft={};reviewKey='';}
  const r=s.review, locked=r&&['pending','saved'].includes(r.status);
  const key=JSON.stringify([s.id,r?.status,s.history.map(h=>h.seq)]);
  if(key!==reviewKey){
   reviewKey=key;$('segments').replaceChildren();
   s.history.forEach((h,i)=>{
    const row=document.createElement('div');row.className='segment';
    const title=document.createElement('strong');title.textContent=`구간 ${i+1} · ${h.start_s??'–'} ~ ${h.end_s??'–'}초`;
    const text=document.createElement('p');text.textContent=h.text||'받아쓴 문장이 없어요.';
    const label=document.createElement('label');label.textContent='분석: '+map[h.emotion][0]+' / 실제 감정 ';
    const sel=document.createElement('select');sel.setAttribute('aria-label',`구간 ${i+1} 감정`);
    for(const [e,v] of Object.entries(map)){const opt=document.createElement('option');opt.value=e;opt.textContent=v[0];sel.append(opt);}
    sel.value=draft[h.seq]??r?.items[i]?.emotion??h.emotion;draft[h.seq]=sel.value;
    sel.disabled=!!locked;sel.onchange=()=>draft[h.seq]=sel.value;
    label.append(sel);row.append(title,text,label);$('segments').append(row);
   });
  }
  $('confirmLabels').disabled=!!locked||submitting;
  $('labelStatus').textContent=r?.status==='saved'?'보드에 감정 라벨을 저장했어요.':r?.status==='pending'?`보드 저장 확인 중 (${r.acked.length}/${r.items.length})`:r?.status==='rejected'?'일부 라벨 저장 실패: '+r.rejected.map(x=>x.reason).join(', ')+' · 장비 확인 후 다시 시도해 주세요.':'모든 구간의 감정을 확인해 주세요.';
  if(r?.status!=='saved')$('record').disabled=true;
 }
 const p=s.personal;
 const pct=v=>typeof v==='number'?Math.round(v*100)+'%':'–';
 const f=v=>typeof v==='number'?v.toFixed(2):'–';
 $('personalStatus').textContent=p?`확인 구간 ${p.n_labels}개 · 평가 ${p.n_test}개 · 정확도 ${pct(p.acc_base)} → ${pct(p.acc_new)} · Macro-F1 ${f(p.f1_base)} → ${f(p.f1_new)} · ${p.adopted?'새 개인 판정기 적용':p.active?'이전 개인 판정기 유지':'기존 방식 유지'}`:'확인된 감정 구간 30개부터 개인 판정기를 학습해요. 이후 새 확인 구간 10개마다 재학습을 검토해요.';
}
$('confirmLabels').onclick=async()=>{
 if(submitting||!session)return;submitting=true;$('confirmLabels').disabled=true;
 try{await post('/api/labels',{id:session.id,items:session.history.map(h=>({seq:h.seq,emotion:draft[h.seq]??h.emotion}))});}
 catch{$('labelStatus').textContent='전송 실패. 서버와 장비 연결을 확인해 주세요.';}
 finally{submitting=false;poll();}
};
