from flask import Flask, request, jsonify, send_from_directory
from threading import Lock
import time, uuid, os, hmac, json
app=Flask(__name__); lock=Lock(); seen=0
state={'id':None,'status':'idle','emotion':'neu','history':[],'started':0,'ended':0,'reason':'','dominant':None}
profile={'status':'waiting','step':0,'total':7}
labels=set('neu hap sad ang fea dis sur'.split())
STORE=os.path.join(os.path.dirname(__file__),'feedback.json')
try:
    with open(STORE,encoding='utf-8') as f: feedback=json.load(f)
except FileNotFoundError: feedback={'pending':{},'reviews':{},'personal':{}}
def persist():
    with open(STORE+'.tmp','w',encoding='utf-8') as f: json.dump(feedback,f,ensure_ascii=False)
    os.replace(STORE+'.tmp',STORE)
def review():
    return feedback['reviews'].get(state['id'])
TOKEN=os.getenv('JOURNAL_TOKEN','local-journal')
@app.get('/')
def index(): return send_from_directory('static','index.html')
@app.get('/api/state')
def snapshot():
    with lock: return jsonify(dict(state,profile=profile,review=review(),personal=feedback['personal'].get(str(profile.get('user'))),connected=time.monotonic()-seen<15 and seen>0))
@app.post('/api/start')
def start():
    with lock:
        if profile['status']!='done' or profile.get('ok') is False or not seen or time.monotonic()-seen>=15 or state['status'] not in ('idle','done'): return jsonify(error='장비 또는 기록 상태 확인'),409
        if state['history'] and state['status']=='done' and (not review() or review()['status']!='saved'): return jsonify(error='먼저 감정을 확인해 주세요'),409
        state.update(id=uuid.uuid4().hex,status='starting',emotion='neu',history=[],started=time.time(),ended=0,reason='',dominant=None)
        return jsonify(state)
@app.post('/api/stop')
def stop():
    with lock:
        if state['status'] in ('starting','listening','thinking','result'): state['status']='stopping'
        return jsonify(state)
@app.post('/api/labels')
def submit_labels():
    d=request.get_json(silent=True) or {}
    with lock:
        if state['status']!='done' or d.get('id')!=state['id']: return jsonify(error='invalid session'),409
        old=review()
        if old and old['status'] in ('pending','saved'): return jsonify(old)
        items=d.get('items')
        if not isinstance(items,list) or len(items)!=len(state['history']) or not items: return jsonify(error='invalid labels'),400
        choices={}
        for it in items:
            if not isinstance(it,dict) or it.get('emotion') not in labels or not isinstance(it.get('seq'),int) or it['seq'] in choices: return jsonify(error='invalid label'),400
            choices[it['seq']]=it['emotion']
        if set(choices)!={h['seq'] for h in state['history']}: return jsonify(error='invalid segments'),400
        batch=[]
        for h in state['history']:
            if h.get('session') is None or h.get('seg') is None: return jsonify(error='missing board segment metadata'),409
            e=choices[h['seq']]
            batch.append(dict(label_id=uuid.uuid4().hex,session=h['session'],seg=h['seg'],emotion=e,pred=h['emotion'],source='user'))
        user=str(profile.get('user'))
        r=dict(status='pending',items=batch,acked=[],rejected=[],user=user)
        feedback['reviews'][state['id']]=r
        for it in batch: feedback['pending'][it['label_id']]=dict(item=it,review_id=state['id'],user=user)
        persist()
        return jsonify(r)
@app.post('/api/device')
def device():
    global seen
    if not hmac.compare_digest(request.headers.get('X-Journal-Token',''),TOKEN): return jsonify(error='unauthorized'),403
    d=request.get_json(silent=True) or {}
    with lock:
        seen=time.monotonic(); event=d.get('event'); status=state['status']
        if event=='profile_status' and isinstance(d.get('profile'),dict):
            profile.update(d['profile'])
        if event=='profile_start':
            profile.clear(); profile.update(status='active',step=0,total=d.get('total',7),user=d.get('user'))
        elif event=='profile_prompt':
            profile.update(status='active',step=d.get('step'),total=d.get('total',7),emotion=d.get('emotion'),text=d.get('text'),retry=d.get('retry',False),heard=None)
        elif event=='profile_heard':
            profile.update(heard={k:d.get(k) for k in ('ok','reason','will_retry')})
        elif event=='profile_done':
            profile.update(status='done',user=d.get('user',profile.get('user')),ok=d.get('ok'),recorded=d.get('recorded'),acc_before=d.get('acc_before'),acc_after=d.get('acc_after'))
        if event=='labels_ack':
            rejected={str(x.get('label_id')):x for x in d.get('rejected',[]) if isinstance(x,dict)}
            for lid in list(d.get('label_ids',[]))+list(rejected):
                p=feedback['pending'].get(lid)
                if not p or p['user']!=str(profile.get('user')): continue
                r=feedback['reviews'][p['review_id']]
                if lid in rejected: r['rejected'].append(rejected[lid])
                else: r['acked'].append(lid)
                del feedback['pending'][lid]
                if len(r['acked'])+len(r['rejected'])==len(r['items']): r['status']='rejected' if r['rejected'] else 'saved'
            persist()
        elif event=='personal':
            feedback['personal'][str(profile.get('user'))]={k:d.get(k) for k in ('n_labels','n_test','acc_base','acc_new','f1_base','f1_new','adopted','active')}
            persist()
        if d.get('id')==state['id'] and state['id'] and status not in ('idle','done'):
            if event=='ready' and status=='starting': state['status']='listening'
            if event=='thinking' and status!='stopping': state['status']='thinking'
            if event=='result':
                e=d.get('emotion'); e='neu' if e=='cal' else e
                if e not in labels: return jsonify(error='invalid emotion'),400
                if not any(x['seq']==d.get('seq') for x in state['history']): state['history'].append({'emotion':e,'seq':d.get('seq'),'duration':max(0,float(d.get('duration',0))),'session':d.get('session'),'seg':d.get('seg'),'text':d.get('text',''),'start_s':d.get('start_s'),'end_s':d.get('end_s'),'decider':d.get('decider'),'probs':d.get('probs',{})})
                state['emotion']=e
                if status!='stopping': state['status']='result'
            if event=='done':
                dominant=d.get('dominant'); dominant='neu' if dominant=='cal' else dominant
                if dominant not in labels or not state['history']: dominant=None
                state.update(status='done',ended=time.time(),reason=d.get('reason','user'),dominant=dominant,emotion=dominant or 'neu')
        return jsonify(id=state['id'],status=state['status'],labels=[p['item'] for p in feedback['pending'].values() if p['user']==str(profile.get('user'))] if profile.get('status')=='done' and profile.get('ok') is not False else [])
if __name__=='__main__': app.run(host='0.0.0.0',port=5000,debug=False)
