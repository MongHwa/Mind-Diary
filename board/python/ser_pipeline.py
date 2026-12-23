# UNO Q 한국어 음성 감정 인식 파이프라인
# UNO Q Korean speech emotion recognition pipeline
# SenseVoice(STT, sherpa-onnx int8) -> TF-IDF 텍스트 감정 + W 음성 감정(ONNX int8) -> 가중 결합
# SenseVoice (STT, sherpa-onnx int8) -> TF-IDF text emotion + W voice emotion (ONNX int8) -> weighted fusion
import os, re, json, time, wave
import numpy as np

class Pipeline:
    def __init__(self, model_dir, sensevoice_dir, threads=4):
        import onnxruntime as ort, sherpa_onnx, joblib
        t0 = time.perf_counter()
        self.cfg = json.load(open(os.path.join(model_dir, 'config.json'), encoding='utf-8'))
        self.labels = self.cfg['eval_labels']
        l2i = {k: int(v) for k, v in self.cfg['audio_label2id'].items()}
        find = lambda n: next((k for k in l2i if k.lower()[:3] == n.lower()[:3]), None)
        self.cols = [l2i[find(l)] for l in self.labels]
        self.calm = l2i[find('calm')] if find('calm') else None
        self.neu = l2i[find('neutral')]
        self.w = float(self.cfg['fusion_weight'])
        self.max_len = int(self.cfg['max_len'])
        self.norm = bool(self.cfg['do_normalize'])
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.ser = ort.InferenceSession(os.path.join(model_dir, 'ser_w.int8.onnx'), so,
                                        providers=['CPUExecutionProvider'])
        t = joblib.load(os.path.join(model_dir, 'text_tfidf.joblib'))
        self.vec, self.clf = t['vec'], t['clf']
        self.tcols = [list(self.clf.classes_).index(l) for l in self.labels]
        model = sorted(f for f in os.listdir(sensevoice_dir) if re.fullmatch(r'model.*\.onnx', f))[0]
        self.stt = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=os.path.join(sensevoice_dir, model), tokens=os.path.join(sensevoice_dir, 'tokens.txt'),
            language='ko', use_itn=True, num_threads=threads)
        self.load_sec = time.perf_counter() - t0

    def stt_text(self, y):
        st = self.stt.create_stream()
        st.accept_waveform(16000, y)
        self.stt.decode_stream(st)
        return re.sub(r'<\|[^|]*\|>', '', st.result.text).strip()

    def text_probs(self, text):
        return self.clf.predict_proba(self.vec.transform([text]))[0][self.tcols]

    def audio_probs(self, y):
        x = np.zeros(self.max_len, np.float32)
        n = min(len(y), self.max_len); x[:n] = y[:n]
        if self.norm:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        lg = self.ser.run(None, {'input_values': x[None]})[0][0]
        p = np.exp(lg - lg.max()); p /= p.sum()
        if self.calm is not None:
            p[self.neu] += p[self.calm]
        q = p[self.cols]
        return q / q.sum()

    def __call__(self, y):
        t = {}
        t0 = time.perf_counter(); text = self.stt_text(y); t['stt'] = time.perf_counter() - t0
        t0 = time.perf_counter(); pt = self.text_probs(text); t['text'] = time.perf_counter() - t0
        text_conf = float(pt.max())
        t0 = time.perf_counter(); pa = self.audio_probs(y); t['ser'] = time.perf_counter() - t0
        p = self.w * pa + (1 - self.w) * pt
        return {'text': text, 'label': self.labels[int(p.argmax())], 'probs': p,
                'text_label': self.labels[int(pt.argmax())], 'text_conf': text_conf,
                'audio_label': self.labels[int(pa.argmax())], 'times': t}

def read_wav(path):
    with wave.open(path, 'rb') as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, \
            '16kHz 모노 16비트 wav만 지원'
        return np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768
