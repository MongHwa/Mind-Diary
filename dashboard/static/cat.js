// ── 고양이 애니메이션 ─────────────────────────────────────────
// ── Cat animation ─────────────────────────────────────────
// static/images 안의 클립을 감정별로 재생합니다.
// Plays the clips in static/images per emotion.
//   in   : 감정이 바뀔 때 처음 한 번만 재생 (inMs = 재생 시간, 프레임 수 x 42ms)
//   in   : played once when the emotion changes (inMs = duration, frames x 42 ms)
//   loop : 그 뒤로 계속 반복 (눈 깜빡임, 고개 돌리기 등)
//   loop : repeats after that (blinking, head turns, etc.)
// 클립은 페이지를 열 때 미리 내려받아 메모리에 두고, 반복 클립도 미리 해독해 둬서
// Clips are downloaded into memory when the page opens, and loop clips are pre-decoded,
// 인트로 -> 반복으로 넘어갈 때 끊기지 않게 합니다.
// so the switch from intro to loop does not stutter.
// 파일이 없으면 자동으로  → 예전 한 번 재생 .webp → .png  순서로 대체됩니다.
// If a file is missing, it falls back automatically to the older play-once .webp -> .png.
const CLIPS={
 neutral:{loop:'neutral_loop.webp'},
 sad:{in:'sad_in.webp',inMs:1008,loop:'sad_loop.webp'},
 angry:{in:'angry_in.webp',inMs:504,loop:'angry_loop.webp'}
};
const IMG_DIR='/static/images/';
const clipBlob={};            // 파일 이름 -> Blob 을 돌려주는 Promise (파일이 없으면 null) / Promise that returns file name -> Blob (null if the file is missing)
let catTimer=null,catToken=0,catUrls=[];
function clipLoad(file){
 return clipBlob[file]||(clipBlob[file]=fetch(IMG_DIR+file).then(r=>r.ok?r.blob():null).catch(()=>null));
}
// 재생할 때마다 새 주소를 만들어서 항상 첫 프레임부터 시작하고, 미리 해독해 둡니다.
// Create a new URL for every play so it always starts from the first frame, and pre-decode it.
async function clipUrl(file){
 const b=await clipLoad(file);if(!b)return null;
 const u=URL.createObjectURL(b);
 try{const im=new Image();im.src=u;await im.decode()}catch{}
 return u;
}
function setCat(u){
 const c=document.getElementById('cat'),old=catUrls.splice(0);
 c.src=u;catUrls.push(u);
 setTimeout(()=>old.forEach(x=>URL.revokeObjectURL(x)),600);
}
Object.values(CLIPS).forEach(k=>[k.in,k.loop].filter(Boolean).forEach(clipLoad));
async function catImage(name){
 const c=document.getElementById('cat');
 if(c.dataset.k===name)return;
 c.dataset.k=name;clearTimeout(catTimer);c.onload=null;c.onerror=null;
 const my=++catToken,clip=CLIPS[name];
 const still=()=>{if(my!==catToken)return;c.onerror=null;c.classList.remove('anim');c.src=IMG_DIR+name+'.png'};
 if(!clip){still();return}
 const legacy=()=>{if(my!==catToken)return;c.onerror=still;c.classList.add('anim');c.src=IMG_DIR+name+'.webp?t='+Date.now()};
 const loopUrl=clipUrl(clip.loop);                 // 반복 클립을 미리 준비 / Prepare the loop clip in advance
 const playLoop=async()=>{
  const u=await loopUrl;if(my!==catToken)return;
  if(!u){legacy();return}
  c.classList.add('anim');c.onerror=legacy;setCat(u);
 };
 if(clip.in){
  const u=await clipUrl(clip.in);if(my!==catToken)return;
  if(!u){playLoop();return}
  c.classList.add('anim');c.onerror=playLoop;setCat(u);
  catTimer=setTimeout(playLoop,clip.inMs);
 }else playLoop();
}

// ── 이미지가 없을 때 대체 그림 ─────────────────────────────────
// ── Placeholder when the image files are missing ─────────────────
// static/images 폴더가 비어 있어도 화면이 깨지지 않도록, 감정 색 원과 기호로 된 그림을 대신 보여 줍니다.
// So the page does not break even if static/images is empty, show a circle in the emotion's color with its symbol instead.
// 고양이 이미지를 static/images 에 다시 넣으면 원래대로 고양이가 나옵니다.
// Put the cat images back into static/images and the cat appears as before.
const CAT_FALLBACK={
 neutral:['중립','#C9B3FF','✦'],happy:['기쁨','#FF8FCB','♡'],sad:['슬픔','#7D9BFF','💧'],
 angry:['분노','#FF5C93','💢'],fearful:['공포','#8E7BFF','✧'],disgust:['혐오','#55D69B','~'],surprised:['놀람','#FFB020','⭐']
};
function catFallbackSrc(name){
 const [ko,color,sym]=CAT_FALLBACK[name]||CAT_FALLBACK.neutral;
 const svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">`+
  `<circle cx="100" cy="100" r="88" fill="${color}" fill-opacity=".35" stroke="${color}" stroke-width="6"/>`+
  `<text x="100" y="112" text-anchor="middle" font-size="72" fill="#3B1D63">${sym}</text>`+
  `<text x="100" y="160" text-anchor="middle" font-size="26" font-weight="700" fill="#3B1D63">${ko}</text></svg>`;
 return 'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
}
function catFallback(img){
 // 파일 이름(neutral.png 등)에서 감정을 읽어 대체 그림으로 바꿈
 // Read the emotion from the file name (neutral.png etc.) and swap in the placeholder
 const m=(img.getAttribute('src')||'').match(/\/static\/images\/([a-z]+)\.png/);
 if(!m)return;
 img.onerror=null;img.classList.remove('anim');img.src=catFallbackSrc(m[1]);
}
// 정지 이미지(.png)를 못 불러오면 대체 그림으로 (움직이는 클립 실패는 cat.js가 .png로 넘겨줌)
// If a still image (.png) fails to load, use the placeholder (failed animated clips are already passed on to .png by cat.js)
document.addEventListener('error',e=>{const t=e.target;if(t&&t.tagName==='IMG')catFallback(t)},true);
// 이 스크립트보다 먼저 실패한 이미지도 처리
// Also handle images that failed before this script loaded
document.querySelectorAll('img').forEach(img=>{if(img.complete&&img.naturalWidth===0)catFallback(img)});
