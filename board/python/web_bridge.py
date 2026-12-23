# Copy beside main.py. Set the laptop LAN address before use.
import json, urllib.request, threading, queue, time
URL='http://192.168.45.210:5000/api/device'
TOKEN='local-journal'
class WebBridge:
    def __init__(self):
        self.prompt_delivered=threading.Event(); self.profile={'status':'waiting'}; self.id=None; self.status='idle'; self.events=queue.Queue(); self.journal=None
    def send(self,event,**kw):
        if event=='profile_prompt': self.prompt_delivered.clear()
        self.events.put(dict(id=self.id,event=event,**kw))
        if event=='profile_prompt': self.prompt_delivered.wait()
    def update_profile(self,event,d):
        if event=='profile_start': self.profile=dict(status='active',step=0,total=d.get('total',7),user=d.get('user'))
        elif event=='profile_prompt': self.profile.update(status='active',step=d.get('step'),total=d.get('total'),emotion=d.get('emotion'),text=d.get('text'),retry=d.get('retry'),heard=None)
        elif event=='profile_heard': self.profile.update(heard={k:d.get(k) for k in ('ok','reason','will_retry')})
        elif event=='profile_done': self.profile.update(status='done',user=d.get('user',self.profile.get('user')),ok=d.get('ok'),recorded=d.get('recorded'),acc_before=d.get('acc_before'),acc_after=d.get('acc_after'))
    def start(self,journal):
        self.journal=journal; threading.Thread(target=self.loop,daemon=True).start()
    def loop(self):
        pending=None
        inflight={}
        while True:
            try:
                if pending is None:
                    try: pending=self.events.get(timeout=.5)
                    except queue.Empty: pending={'event':'profile_status','profile':self.profile.copy()}
                req=urllib.request.Request(URL,data=json.dumps(pending).encode(),headers={'Content-Type':'application/json','X-Journal-Token':TOKEN})
                with urllib.request.urlopen(req,timeout=2) as r: d=json.load(r)
                self.update_profile(pending.get('event'),pending)
                if pending.get('event')=='profile_prompt': self.prompt_delivered.set()
                pending=None
                if d['status']=='starting' and d['id']!=self.id:
                    self.id=d['id']; self.journal.web_enabled.set(); self.send('ready')
                if d['status']=='stopping' and d['id']==self.id and self.status!='stopping': self.journal.request_end('web')
                self.status=d['status']
                if d.get('labels') and self.journal is not None:
                    now=time.monotonic()
                    offered={x['label_id'] for x in d['labels']}
                    inflight={k:v for k,v in inflight.items() if k in offered}
                    fresh=[x for x in d['labels'] if now-inflight.get(x['label_id'],-100)>=15]
                    if fresh:
                        self.journal.receive_labels(fresh)
                        inflight.update({x['label_id']:now for x in fresh})   # 대시보드에서 확인·수정한 감정 → labels.csv, 응답으로 labels_ack / Emotions confirmed/corrected on the dashboard -> labels.csv, reply with labels_ack
            except Exception: time.sleep(1)
