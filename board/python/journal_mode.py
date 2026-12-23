# 저널링 모드: 마이크를 계속 들으면서 말이 끊길 때마다 그 구간의 감정을 판정하고,
# Journaling mode: keep listening to the mic, classify the emotion of each segment whenever speech pauses,
# 오래 조용하거나 최대 시간이 되면 그 기록(세션) 전체의 감정 흐름을 요약한다.
# and summarize the emotion flow of the whole record (session) after a long silence or the maximum time.
#
# 스레드 3개: 마이크 읽기(mic_input.Listener) → 구간 자르기(Journal._segmenter) → 판정(Journal._worker)
# 3 threads: mic reading (mic_input.Listener) -> segmentation (Journal._segmenter) -> classification (Journal._worker)
# 판정하는 동안에도 마이크는 계속 들으므로, live 모드와 달리 분석 중에 한 말도 버리지 않는다.
# The mic keeps listening during classification, so unlike live mode, speech during analysis is not lost.
import os, re, csv, json, time, queue, threading, datetime
import numpy as np
from mic_input import SR, rms, write_wav
from personal_model import PersonalModel, features, read_csv, append_csv

KO = {'neutral': '중립', 'happy': '기쁨', 'sad': '슬픔', 'angry': '분노',
      'fearful': '공포', 'disgust': '혐오', 'surprised': '놀람'}


class Journal:
    def __init__(self, pipe, listener, prepare, rec_dir, show, icon_of, icon_listen, kst, channel,
                 end_silence=0.8, min_speech=0.4, max_speech=12.0, pre_roll=0.3,
                 session_gap=20.0, session_max_min=10.0, max_windows=2, save_wav=True,
                 end_phrases=('기록 끝', '일기 끝', '오늘은 여기까지'), audio_bias_path=None,
                 stt_ch=None, ser_ch=None, voice_override=0.5, prepare_ser=None):
        self.pipe, self.lis, self.prepare = pipe, listener, prepare
        self.prepare_ser = prepare_ser or prepare      # 음성 감정 채널 전처리 (크기 보정 하한을 따로 둘 수 있음) / Preprocessing for the voice emotion channel (can have its own loudness lower limit)
        self.show, self.icon_of, self.icon_listen, self.kst, self.channel = show, icon_of, icon_listen, kst, channel
        self.end_silence, self.min_speech, self.max_speech, self.pre_roll = end_silence, min_speech, max_speech, pre_roll
        self.session_gap, self.session_max = session_gap, session_max_min * 60
        self.max_windows, self.save_wav = max_windows, save_wav
        self.dir = os.path.join(rec_dir, 'journal')
        os.makedirs(self.dir, exist_ok=True)
        self.log_path = os.path.join(rec_dir, 'journal_log.csv')
        self.feat_path = os.path.join(rec_dir, 'personal_features.csv')   # 구간마다 개인 판정기 입력 (보정 전 음성·문장 확률) / Personal classifier input per segment (voice and sentence probabilities before calibration)
        self.label_path = os.path.join(rec_dir, 'labels.csv')             # 대시보드에서 확인·수정한 감정 / Emotions confirmed or corrected on the dashboard
        self.pm_path = os.path.join(rec_dir, 'personal_model.json')
        self.pm = None                                                     # 개인 판정기 (enable_personal_model로 켬) / Personal classifier (turned on with enable_personal_model)
        self.ses_path = os.path.join(rec_dir, 'journal_sessions.csv')
        self.bias = np.asarray(getattr(pipe, 'bias', np.zeros(len(pipe.labels))), np.float32)
        # 음성 모델의 중립 쏠림 보정 (Colab Step 13-6이 config.json에 넣은 값, 없으면 보정 안 함)
        # Neutral-bias correction of the voice model (values Colab Step 13-6 put in config.json; no correction if absent)
        ab, self.w = getattr(pipe, 'cfg', {}).get('audio_bias') or {}, pipe.w
        if audio_bias_path and os.path.exists(audio_bias_path):      # models/audio_bias.json이 있으면 그 값을 씀 / Use models/audio_bias.json if it exists
            j = json.load(open(audio_bias_path, encoding='utf-8'))
            ab, self.w = j['audio_bias'], float(j.get('fusion_weight', pipe.w))
        self.audio_bias = np.array([float(ab.get(l, 0.0)) for l in pipe.labels], np.float32)
        if ab:
            print('음성 보정값:', {KO.get(l, l): round(float(v), 2) for l, v in zip(pipe.labels, self.audio_bias)},
                  f'· 결합 가중치 {self.w}', flush=True)
        self.jobs = queue.Queue()
        # 음성 우선: 문장이 중립인데 음성이 다른 감정을 이 확률 이상으로 확신하면 음성 판정을 따름 (0이면 끔)
        # Voice override: if the sentence is neutral but the voice is at least this confident about another emotion, follow the voice (0 = off)
        self.voice_override = float(voice_override or 0)
        self.personal = None                     # 개인 평균 보정값 (profile_mode.personal_shift가 채움) / Personal average offsets (filled by profile_mode.personal_shift)
        # 채널: 구간 나누기는 listener.ch, 받아쓰기·음성 감정은 각각 따로 고를 수 있음 (XVF3800은 두 채널을 함께 보냄)
        # Channels: segmentation uses listener.ch; transcription and voice emotion can each be chosen separately (XVF3800 sends both channels together)
        last = listener.nch - 1
        self.vad_ch = listener.ch
        self.stt_ch = min(listener.ch if stt_ch is None else stt_ch, last)
        self.ser_ch = min(listener.ch if ser_ch is None else ser_ch, last)
        self.end_phrases = [self._norm(p) for p in end_phrases]
        self._end_req = threading.Event()   # 사용자가 기록을 끝내 달라고 함 (음성 명령·종료 파일) / User asked to end the record (voice command or stop file)
        self._end_reason = 'user'
        self.web = None
        self.web_enabled = threading.Event()
        self.rows = {}           # 세션 id -> 판정 결과 목록 / session id -> list of classification results

    # ---------- 시작 ----------
    # ---------- Start ----------
    def start(self):
        self.lis.resume()        # 이전 소리를 비우고 계속 듣기 (pause하지 않음) / Discard earlier audio and keep listening (no pause)
        threading.Thread(target=self._segmenter, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        self.show(self.icon_listen)

    def now(self):
        return datetime.datetime.now(self.kst)

    # ---------- 사용자가 끝내기 ----------
    # ---------- User ends the record ----------
    def request_end(self, reason='user'):
        """지금 기록을 끝내고 요약한다. 말하던 중이면 그 구간까지 판정한 뒤 끝냄 (어느 스레드에서 불러도 됨)
        End the current record and summarize. If the user is mid-speech, classify up to that segment first (callable from any thread)"""
        self._end_reason = reason
        self._end_req.set()

    @staticmethod
    def _norm(t):
        return re.sub(r'[\s\W_]+', '', t or '')

    def is_end_command(self, text):
        """짧은 발화가 종료 문장을 담고 있으면 True (긴 이야기 속에 우연히 섞인 경우는 무시)
        True if a short utterance contains an end phrase (ignored when it appears by chance inside a long story)"""
        t = self._norm(text)
        return any(p and p in t and len(t) <= len(p) + 6 for p in self.end_phrases)

    # ---------- 구간 자르기 (live 모드의 발화 검출과 같은 규칙, 단 멈추지 않음) ----------
    # ---------- Segmentation (same rules as live-mode speech detection, but never pauses) ----------
    def _segmenter(self):
        L = self.lis
        clock = 0                                 # 앱 시작 후 받은 샘플 수 / Number of samples received since app start
        pre, pre_n = [], 0
        buf, in_speech, on, silence, voiced, seg_start = [], False, 0, 0.0, 0.0, 0
        ses, ses_start, last_speech = None, 0, 0
        idx = 0
        while True:
            try:
                x2 = L.split(L.q.get(timeout=0.5))      # (샘플 수, 채널 수): 모든 채널을 보관 / (samples, channels): keep all channels
                x = x2[:, self.vad_ch]                  # 구간 나누기는 이 채널로 / Segmentation uses this channel
            except queue.Empty:
                continue
            n, d, lv = len(x), len(x) / SR, rms(x)
            clock += n

            if self.web is not None and not self.web_enabled.is_set() and not self._end_req.is_set():
                pre, pre_n, buf, in_speech, on = [], 0, [], False, 0
                continue

            if self._end_req.is_set():           # 사용자가 끝내기를 요청함 / User requested to end
                self._end_req.clear()
                if self.web is not None: self.web_enabled.clear()
                if ses is None and in_speech and voiced >= self.min_speech:
                    ses_start = seg_start
                    ses = (self.now() - datetime.timedelta(seconds=(clock - seg_start) / SR)).strftime('%Y%m%d_%H%M%S')
                    self.rows[ses] = []
                    idx = 0
                if ses is None:
                    if self.web is not None: self.jobs.put(('end', None, self._end_reason))
                    in_speech, on, pre, pre_n = False, 0, [], 0
                    print('(끝낼 기록이 없음: 아직 말한 구간이 없습니다)', flush=True)
                else:
                    if in_speech and voiced >= self.min_speech:   # 말하던 구간은 판정까지 마침 / Finish classifying the segment that was being spoken
                        idx += 1
                        self.jobs.put(('seg', ses, idx, (seg_start - ses_start) / SR, (clock - ses_start) / SR,
                                       np.concatenate(buf).astype(np.float32), time.perf_counter()))
                    in_speech, on, pre, pre_n = False, 0, [], 0
                    self.jobs.put(('end', ses, self._end_reason)); ses = None
                    self.show(self.icon_listen)
                continue

            if not in_speech:
                pre.append(x2); pre_n += n
                while pre and pre_n - len(pre[0]) >= self.pre_roll * SR:
                    pre_n -= len(pre.pop(0))
                if lv > max(L.noise * L.start_ratio, L.min_level):
                    on += 1
                    if on >= 2:                   # 두 묶음 연속으로 크면 말 시작 / Loud for two consecutive chunks = speech starts
                        in_speech, buf = True, list(pre)
                        seg_start = clock - sum(len(b) for b in buf)
                        silence, voiced = 0.0, 2 * d
                else:
                    on = 0
                    if lv < L.noise * L.start_ratio:
                        L.noise = max(0.95 * L.noise + 0.05 * lv, 1e-5)
                # 세션 끝: 오래 조용함
                # Session end: long silence
                if ses and (clock - last_speech) / SR >= self.session_gap:
                    self.jobs.put(('end', ses, 'silence')); ses = None
                    if self.web is not None: self.web_enabled.clear()
                    self.show(self.icon_listen)
                continue

            buf.append(x2)
            if lv < max(L.noise * L.end_ratio, L.min_level * 0.7):
                silence += d
            else:
                silence, voiced = 0.0, voiced + d
            total = (clock - seg_start) / SR
            too_long_session = ses is not None and (clock - ses_start) / SR >= self.session_max
            hit_max = total >= self.max_speech and silence < self.end_silence and not too_long_session
            if silence >= self.end_silence or hit_max or too_long_session:
                y = np.concatenate(buf).astype(np.float32)
                rest = None
                if hit_max:                       # 최대 길이: 마지막 3초 중 가장 조용한 곳(숨 쉬는 곳)에서 자르고 / Max length: cut at the quietest point (a breath) within the last 3 s,
                    cut = self._quiet_cut(y[:, self.vad_ch])   # 나머지는 다음 구간의 앞부분으로 넘김 (단어 중간에서 끊기지 않게) / and carry the rest over as the start of the next segment (so words are not cut in the middle)
                    y, rest = y[:cut], y[cut:]
                seg_end = seg_start + len(y)
                in_speech, on, pre, pre_n = False, 0, [], 0
                if voiced < self.min_speech:      # 기침·딸깍 소리는 버림 / Discard coughs and clicks
                    continue
                if ses is None:                   # 새 기록 시작 / Start a new record
                    ses_start = seg_start
                    ses = (self.now() - datetime.timedelta(seconds=(clock - seg_start) / SR)).strftime('%Y%m%d_%H%M%S')
                    self.rows[ses] = []
                    idx = 0
                    print(f'\n== 기록 시작 {ses}', flush=True)
                idx += 1
                last_speech = clock
                self.jobs.put(('seg', ses, idx, (seg_start - ses_start) / SR, (seg_end - ses_start) / SR,
                               y, time.perf_counter()))
                if rest is not None and len(rest):
                    in_speech, buf = True, [rest]
                    seg_start, silence, voiced = seg_end, 0.0, len(rest) / SR
                if too_long_session:
                    self.jobs.put(('end', ses, 'max_time')); ses = None
                    if self.web is not None: self.web_enabled.clear()

    @staticmethod
    def _quiet_cut(y, search=3.0, frame=320):
        """y의 마지막 search초(단 뒤쪽 절반 안) 중 0.1초 평균 음량이 가장 작은 지점의 위치
        Position of the point with the lowest 0.1 s average volume within the last `search` seconds of y (but within the back half)"""
        lo = max(int(len(y) - search * SR), len(y) // 2)
        nf = (len(y) - lo) // frame
        if nf < 5:
            return len(y)
        e = np.sqrt((y[lo:lo + nf * frame].reshape(nf, frame) ** 2).mean(1))
        e = np.convolve(e, np.ones(5) / 5, mode='same')
        return lo + int(e[2:-2].argmin() + 2) * frame + frame // 2

    # ---------- 판정 ----------
    # ---------- Classification ----------
    def ser_probs(self, y):
        win = self.pipe.max_len
        if len(y) <= win:
            return self.pipe.audio_probs(y), 1
        starts = list(range(0, len(y) - win + 1, win))
        if len(y) - (starts[-1] + win) >= 1.5 * SR:      # 남은 꼬리가 1.5초 이상이면 마지막 창 추가 / Add a final window if the remaining tail is 1.5 s or longer
            starts.append(len(y) - win)
        if self.max_windows and len(starts) > self.max_windows:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, self.max_windows).round().astype(int)]
        P = np.mean([self.pipe.audio_probs(y[s:s + win]) for s in starts], axis=0)
        return P / P.sum(), len(starts)

    def judge(self, y, text=None, t_stt=0.0):
        p_ = self.pipe
        if text is None:
            t0 = time.perf_counter(); text = p_.stt_text(y); t_stt = time.perf_counter() - t0
        if text:
            pt = p_.text_probs(text); pt = pt / pt.sum()
        else:
            pt = np.full(len(p_.labels), 1 / len(p_.labels))
        t0 = time.perf_counter(); pa, n_win = self.ser_probs(y); t_ser = time.perf_counter() - t0
        pa_raw = pa.copy()                       # 보정 전 음성 확률 (보정 녹음 모드가 보정값을 고를 때 씀) / Voice probabilities before calibration (used when the calibration recording mode picks offsets)
        probs, pa, override = self.rule(pa_raw, pt, bool(text))
        used = 'rule'
        if self.pm is not None and self.pm.theta is not None:     # 개인 판정기가 켜져 있으면 그것으로 최종 판정 / If the personal classifier is on, use it for the final decision
            probs, override, used = self.pm.probs(pa_raw, pt), False, 'personal'
        return {'decider': used, 'text': text, 'label': p_.labels[int(probs.argmax())], 'probs': probs, 'override': override,
                'text_label': p_.labels[int(pt.argmax())] if text else '', 'text_conf': float(pt.max()) if text else 0.0,
                'audio_label': p_.labels[int(pa.argmax())], 'audio_probs': pa, 'audio_probs_raw': pa_raw,
                'text_probs': pt, 'n_win': n_win,
                'stt_s': t_stt, 'ser_s': t_ser}

    def rule(self, pa_raw, pt, has_text):
        """지금 규칙: 음성 보정(데이터셋 + 개인) → 결합 가중치로 섞기 → 음성 우선 규칙. (최종 확률, 보정 후 음성 확률, 음성 우선 여부)
        Current rule: voice calibration (dataset + personal) -> mix with the fusion weight -> voice override rule. Returns (final probs, calibrated voice probs, whether voice override applied)"""
        pa = pa_raw
        shift = self.audio_bias + (self.personal if self.personal is not None else 0.0)
        if np.any(shift):                        # 데이터셋 보정(audio_bias) + 개인 보정(personal)을 로그 확률에 더함 / Add dataset offsets (audio_bias) + personal offsets (personal) to the log probabilities
            la = np.log(pa_raw + 1e-9) + shift
            pa = np.exp(la - la.max()); pa /= pa.sum()
        w = self.w if has_text else 1.0          # 받아쓴 글자가 없으면 음성만으로 / If no text was transcribed, use voice only
        lp = np.log(w * pa + (1 - w) * pt + 1e-9) + self.bias
        probs = np.exp(lp - lp.max()); probs /= probs.sum()
        # 문장이 중립인데 음성이 다른 감정을 확신하면 음성을 따름
        # If the sentence is neutral but the voice is confident about another emotion, follow the voice
        neu = self.pipe.labels.index('neutral') if 'neutral' in self.pipe.labels else -1
        override = bool(self.voice_override and has_text and int(pt.argmax()) == neu
                        and int(pa.argmax()) != neu and float(pa.max()) >= self.voice_override)
        if override:
            probs = pa.copy()
        return probs, pa, override

    # ---------- 개인 판정기 ----------
    # ---------- Personal classifier ----------
    def enable_personal_model(self, reg=0.05, min_labels=30, retrain_every=10):
        """main.py에서 개인 보정(self.personal)을 정한 뒤 부름. 저장된 판정기가 있으면 불러옴
        Called from main.py after the personal offsets (self.personal) are set. Loads a saved classifier if there is one"""
        shift = self.audio_bias + (self.personal if self.personal is not None else 0.0)
        self.pm = PersonalModel(self.pipe.labels, self.w, shift, reg, min_labels, retrain_every)
        n = len(self._labels())
        if self.pm.load(self.pm_path):
            i = self.pm.info
            print(f"개인 판정기 사용 중: 확인 구간 {i.get('n_labels')}개로 학습 · 최근 구간 정확도 "
                  f"{i.get('acc_base', 0):.0%} → {i.get('acc_new', 0):.0%} (지금 확인 구간 {n}개)", flush=True)
        else:
            print(f'개인 판정기 대기: 확인 구간 {n}개 / {min_labels}개부터 학습', flush=True)

    def receive_labels(self, items):
        """대시보드가 보낸 확인·수정 라벨 (web_bridge 스레드에서 부름). 판정 스레드에서 차례로 처리
        Confirmed/corrected labels sent by the dashboard (called from the web_bridge thread). Processed in order on the classification thread"""
        self.jobs.put(('labels', items))

    def _labels(self):
        """(session, seg) -> 마지막 라벨 행
        (session, seg) -> last label row"""
        return {(r['session'], r['seg']): r for r in read_csv(self.label_path)}

    def _code(self, emo):
        e = (emo or '').strip().lower()[:3]
        return next((l for l in self.pipe.labels if l.startswith(e)), None) if e else None

    def _on_labels(self, items):
        seen = {r['label_id'] for r in read_csv(self.label_path)}
        feats = {(r['session'], r['seg']) for r in read_csv(self.feat_path)}
        ok, bad = [], []
        for it in items or []:
            lid = str(it.get('label_id', ''))
            if lid and lid in seen:              # 이미 저장한 라벨을 서버가 다시 보냄 → 확인만 다시 / Server re-sent a label that is already saved -> just acknowledge again
                ok.append(lid); continue
            lab, key = self._code(it.get('emotion')), (str(it.get('session', '')), str(it.get('seg', '')))
            if not lid or lab is None or key not in feats:
                bad.append({'label_id': lid, 'reason': 'unknown_emotion' if lab is None else
                            ('unknown_segment' if key not in feats else 'no_label_id')}); continue
            append_csv(self.label_path, {'label_id': lid, 'session': key[0], 'seg': key[1], 'emotion': lab,
                                         'pred': it.get('pred', ''), 'source': it.get('source', 'user'),
                                         'time': self.now().strftime('%Y%m%d_%H%M%S')})
            seen.add(lid); ok.append(lid)
        if self.web is not None:
            self.web.send('labels_ack', label_ids=ok, rejected=bad)
        if ok:
            print(f'확인 라벨 {len(ok)}개 저장' + (f' · 거절 {len(bad)}개' if bad else ''), flush=True)
        self.maybe_retrain()

    def maybe_retrain(self, force=False):
        if self.pm is None:
            return None
        L = self._labels()
        n, last = len(L), int(self.pm.info.get('n_labels', 0) or 0)
        if not force and (n < self.pm.min_labels or n - last < self.pm.retrain_every):
            return None
        F = {(r['session'], r['seg']): r for r in read_csv(self.feat_path)}
        labs = self.pipe.labels
        keys = [k for k in L if k in F]
        if len(keys) < max(10, self.pm.min_labels if not force else 10):
            return None
        ar = np.array([[float(F[k][f'ar_{l}']) for l in labs] for k in keys])
        pt = np.array([[float(F[k][f't_{l}']) for l in labs] for k in keys])
        ht = np.array([F[k]['has_text'] == '1' for k in keys])
        X = np.array([features(a, t) for a, t in zip(ar, pt)])
        y = np.array([labs.index(L[k]['emotion']) for k in keys])
        base = np.array([int(self.rule(a, t, h)[0].argmax()) for a, t, h in zip(ar, pt, ht)])
        order = np.array([f'{k[0]}_{int(k[1]):04d}' for k in keys])
        i = self.pm.train(X, y, base, order)
        self.pm.save(self.pm_path)
        print(f"개인 판정기 다시 학습: 확인 구간 {i['n_labels']}개 · 최근 {i['n_test']}개 정확도 "
              f"{i['acc_base']:.0%} → {i['acc_new']:.0%} · macro-F1 {i['f1_base']:.2f} → {i['f1_new']:.2f} "
              f"→ {'교체' if i['adopted'] else '지금 방식 유지'}", flush=True)
        if self.web is not None:
            self.web.send('personal', **i)
        return i

    def _worker(self):
        while True:
            job = self.jobs.get()
            try:
                if job[0] == 'end':
                    self.summarize(job[1], job[2])
                elif job[0] == 'labels':
                    self._on_labels(job[1])
                else:
                    self.process(*job[1:])
            except Exception as e:
                print('저널 판정 오류 (다음 구간 계속):', repr(e), flush=True)

    def process(self, ses, idx, start, end, y2, ended_at):
        if self.web is not None: self.web.send('thinking')
        raw_stt, raw_ser = y2[:, self.stt_ch], y2[:, self.ser_ch]
        y_stt, g_stt = self.prepare(raw_stt)
        y, g = self.prepare_ser(raw_ser)
        clip = float(np.mean(np.abs(raw_ser) >= 0.98)) if len(raw_ser) else 0.0   # 찌그러진(클리핑) 샘플 비율 / Ratio of clipped samples
        if len(y) < 0.3 * SR and len(y_stt) < 0.3 * SR:
            return
        if len(y) < 0.3 * SR:                     # 음성 채널이 너무 짧게 잘리면 받아쓰기 채널로 대신 / If the voice channel is cut too short, use the transcription channel instead
            y, g = y_stt, g_stt
        t0 = time.perf_counter(); text = self.pipe.stt_text(y_stt) if len(y_stt) >= 0.3 * SR else ''
        t_stt = time.perf_counter() - t0
        if self.is_end_command(text):            # "기록 끝": 감정 통계에 넣지 않고 기록을 끝냄 / "End record": end the record without counting it in the emotion stats
            print(f"[{ses} #{idx}] '{text}' -> 종료 명령, 기록을 마칩니다", flush=True)
            self.request_end('voice')
            return
        out = self.judge(y, text, t_stt)
        lag = time.perf_counter() - ended_at
        lab = out['label']
        fname = f'{ses}_{idx:03d}_journal_{lab[:3]}.wav'
        if self.save_wav:
            write_wav(os.path.join(self.dir, fname), raw_stt)          # 다시 듣기용 (받아쓰기 채널) / For playback (transcription channel)
            if self.ser_ch != self.stt_ch:
                write_wav(os.path.join(self.dir, fname[:-4] + f'_ch{self.ser_ch}.wav'), raw_ser)   # 음성 감정 채널 / Voice emotion channel
        row = {'time': self.now().strftime('%Y%m%d_%H%M%S'), 'mode': 'journal',
               'file': f'journal/{fname}' if self.save_wav else '', 'expected': '',
               'pred': lab, 'text': out['text'], 'text_label': out['text_label'],
               'text_conf': round(out['text_conf'], 4), 'audio_label': out['audio_label'],
               'channel': f'{self.stt_ch}/{self.ser_ch}', 'gain': round(g, 2), 'dur': round(len(y) / SR, 2),
               'stt_s': round(out['stt_s'], 3), 'ser_s': round(out['ser_s'], 3),
               'total_s': round(out['stt_s'] + out['ser_s'], 3)}
        row.update({f'p_{l}': round(float(p), 4) for l, p in zip(self.pipe.labels, out['probs'])})
        row.update({f'a_{l}': round(float(p), 4) for l, p in zip(self.pipe.labels, out['audio_probs'])})  # 음성 모델만의 확률 / Voice-model-only probabilities
        row.update({f'ar_{l}': round(float(p), 4) for l, p in zip(self.pipe.labels, out['audio_probs_raw'])})  # 보정 전 / Before calibration
        row.update({'session': ses, 'seg': idx, 'seg_start_s': round(start, 2), 'seg_end_s': round(end, 2),
                    'n_win': out['n_win'], 'lag_s': round(lag, 2), 'gain_stt': round(g_stt, 2),
                    'stt_ch': self.stt_ch, 'ser_ch': self.ser_ch, 'vad_ch': self.vad_ch,
                    'voice_override': int(out['override']), 'clip_ser': round(clip, 4),
                    'raw_rms_ser': round(rms(raw_ser), 4), 'personal': int(self.personal is not None),
                    'audio_label_raw': self.pipe.labels[int(np.argmax(out['audio_probs_raw']))],
                    'decider': out['decider']})
        self._append(self.log_path, row)
        self.rows.setdefault(ses, []).append(row)
        feat = {'session': ses, 'seg': idx, 'time': row['time'], 'has_text': int(bool(out['text'])),
                'pred': lab, 'decider': out['decider'], 'file': row['file']}
        feat.update({f'ar_{l}': round(float(p), 5) for l, p in zip(self.pipe.labels, out['audio_probs_raw'])})
        feat.update({f't_{l}': round(float(p), 5) for l, p in zip(self.pipe.labels, out['text_probs'])})
        self._append(self.feat_path, feat)
        top = np.argsort(out['probs'])[::-1][:3]
        ai = np.argsort(out['audio_probs'])[::-1][:2]
        atop = ' '.join(f"{KO.get(self.pipe.labels[i], '')} {out['audio_probs'][i]:.2f}" for i in ai)
        tops = ' '.join(f"{KO.get(self.pipe.labels[i], self.pipe.labels[i])} {out['probs'][i]:.2f}" for i in top)
        print(f"[{ses} #{idx} {start:5.1f}~{end:5.1f}s] {KO.get(lab, lab)}{' (음성 우선)' if out['override'] else ''}  [{tops}]\n"
              f"   문장 '{out['text']}' -> {KO.get(out['text_label'], '-')} | 음성 {atop} "
              f"(창 {out['n_win']}개, 크기 x{g:.2f}{' 클리핑 %.1f%%' % (clip * 100) if clip > 0.001 else ''}) | 판정 {row['total_s']:.1f}s · 말 끝->결과 {lag:.1f}s · 대기 {self.jobs.qsize()}",
              flush=True)
        self.show(self.icon_of(lab))
        if self.web is not None:
            self.web.send('result', emotion=lab[:3].lower(), seq=idx, duration=end-start,
                          session=ses, seg=idx, start_s=round(start, 2), end_s=round(end, 2), text=out['text'],
                          decider=out['decider'], probs={l[:3]: round(float(p), 3) for l, p in zip(self.pipe.labels, out['probs'])})

    def summarize(self, ses, reason):
        rows = self.rows.pop(ses, [])
        if not rows:
            if self.web is not None: self.web.send('done', reason=reason)
            return
        labels = self.pipe.labels
        dur = {l: 0.0 for l in labels}
        for r in rows:
            dur[r['pred']] += r['seg_end_s'] - r['seg_start_s']
        speech = sum(dur.values()) or 1e-9
        order = sorted(labels, key=lambda l: -dur[l])
        flow = [rows[0]['pred']]
        for r in rows[1:]:
            if r['pred'] != flow[-1]:
                flow.append(r['pred'])
        parts = np.array_split(np.arange(len(rows)), 3) if len(rows) >= 3 else [np.arange(len(rows))]
        part_main = []
        for idx in parts:
            d = {}
            for i in idx:
                d[rows[i]['pred']] = d.get(rows[i]['pred'], 0) + rows[i]['seg_end_s'] - rows[i]['seg_start_s']
            part_main.append(max(d, key=d.get))
        lag = [r['lag_s'] for r in rows]
        dominant = order[0]
        why = {'silence': '오래 조용해서', 'max_time': '최대 시간이 되어', 'voice': '종료 명령으로',
               'file': '종료 파일로'}.get(reason, '사용자 요청으로')
        print(f"\n== 기록 요약 {ses} ({why} 끝남)\n"
              f"   구간 {len(rows)}개 · 말한 시간 {speech:.0f}초 · 기록 길이 {rows[-1]['seg_end_s']:.0f}초\n"
              f"   감정 비율: " + ' · '.join(f'{KO.get(l, l)} {dur[l] / speech:.0%}' for l in order if dur[l] > 0) + "\n"
              f"   흐름: " + ' → '.join(KO.get(l, l) for l in flow) + "\n"
              f"   처음·중간·끝: " + ' · '.join(KO.get(l, l) for l in part_main) + "\n"
              f"   말 끝->결과: 중앙값 {np.median(lag):.1f}s · 최대 {max(lag):.1f}s", flush=True)
        srow = {'session': ses, 'end_time': self.now().strftime('%Y%m%d_%H%M%S'), 'end_reason': reason,
                'n_segments': len(rows), 'speech_s': round(speech, 1), 'length_s': rows[-1]['seg_end_s'],
                'dominant': dominant, 'flow': '>'.join(flow), 'parts': '>'.join(part_main),
                'lag_median_s': round(float(np.median(lag)), 2)}
        srow.update({f'ratio_{l}': round(dur[l] / speech, 3) for l in labels})
        self._append(self.ses_path, srow)
        self.show(self.icon_of(dominant))
        if self.web is not None: self.web.send('done', reason=reason, dominant=dominant[:3].lower())

    @staticmethod
    def _append(path, row):
        if os.path.exists(path):                  # 열 구성이 바뀐 예전 파일은 이름을 바꿔 보관하고 새로 시작 / Rename and keep an old file whose columns changed, then start a new one
            with open(path, encoding='utf-8') as f:
                head = f.readline().strip().split(',')
            if head != list(row):
                old = path[:-4] + datetime.datetime.now().strftime('_old_%Y%m%d_%H%M%S.csv')
                os.rename(path, old)
                print(f'(열 구성이 바뀌어 예전 기록을 {os.path.basename(old)}로 옮김)', flush=True)
        new = not os.path.exists(path)
        with open(path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
