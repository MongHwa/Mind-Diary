# ReSpeaker XVF3800(USB) 마이크 입력 -> 16kHz float32 발화 구간
# ReSpeaker XVF3800 (USB) mic input -> 16 kHz float32 speech segments
# App Lab Microphone API(arduino.app_peripherals.microphone)를 쓰고, 넘파이만으로 처리한다.
# Uses the App Lab Microphone API (arduino.app_peripherals.microphone) and processes with numpy only.
import time, wave, queue, threading, collections
import numpy as np

SR = 16000


# ---------- 신호 처리 (학습 전처리와 맞춤) ----------
# ---------- Signal processing (matched to training preprocessing) ----------
def rms(y):
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if len(y) else 0.0


def trim_silence(y, top_db=30, frame=2048, hop=512):
    """librosa.effects.trim(y, top_db=30)과 같은 규칙. Step 3 전처리와 똑같이 앞뒤 무음을 자른다.
    Same rule as librosa.effects.trim(y, top_db=30). Trims leading/trailing silence exactly like the Step 3 preprocessing."""
    if len(y) == 0:
        return y
    yp = np.pad(y, frame // 2)
    n = 1 + (len(yp) - frame) // hop
    if n <= 0:
        return y
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    p = np.mean(np.square(yp[idx], dtype=np.float64), axis=1)
    db = 10 * np.log10(np.maximum(p, 1e-10)) - 10 * np.log10(max(p.max(), 1e-10))
    nz = np.flatnonzero(db > -top_db)
    if len(nz) == 0:
        return y[:0]
    return y[nz[0] * hop: min(len(y), (nz[-1] + 1) * hop)]


def match_level(y, target_rms, min_gain=0.25, max_gain=8.0):
    """발화 크기를 학습 데이터(표본 wav) 평균 크기에 맞춘다. 음성 모델은 입력 정규화를 하지 않으므로 크기에 민감하다.
    Match utterance loudness to the average of the training data (sample wavs). The voice model does no input normalization, so it is sensitive to loudness."""
    r = rms(y)
    if r < 1e-6 or not target_rms:
        return y, 1.0
    g = float(np.clip(target_rms / r, min_gain, max_gain))
    return np.clip(y * g, -1.0, 1.0).astype(np.float32), g


def resample(y, sr_in, sr_out=SR):
    if sr_in == sr_out or len(y) == 0:
        return y
    n = int(round(len(y) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)


def write_wav(path, y, sr=SR):
    y16 = (np.clip(y, -1, 1) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(y16.tobytes())


def to_float(chunk):
    if chunk.dtype == np.int16:
        return chunk.astype(np.float32) / 32768
    if chunk.dtype == np.int32:
        return chunk.astype(np.float32) / 2147483648
    if chunk.dtype == np.uint8:
        return (chunk.astype(np.float32) - 128) / 128
    return chunk.astype(np.float32)


# ---------- 마이크 열기 ----------
# ---------- Open the mic ----------
def list_devices():
    """App Lab이 보는 마이크 목록 (버전에 따라 없을 수 있음)
    List of mics App Lab sees (may be missing depending on the version)"""
    try:
        from arduino.app_peripherals.microphone import ALSAMicrophone
        return {'usb': ALSAMicrophone.list_usb_devices(), 'all': ALSAMicrophone.list_devices()}
    except Exception as e:
        return {'error': repr(e)}


def open_microphone(device=None, channels=2, buffer_size=1024):
    from arduino.app_peripherals.microphone import Microphone
    try:   # 현재 App Lab (sample_rate / buffer_size) / Current App Lab (sample_rate / buffer_size)
        kw = dict(sample_rate=SR, channels=channels, format=np.int16, buffer_size=buffer_size, shared=False)
        mic = Microphone(device, **kw) if device is not None else Microphone(**kw)
    except TypeError:   # 예전 App Lab (rate / periodsize) / Older App Lab (rate / periodsize)
        mic = Microphone(device if device is not None else 0, rate=SR, channels=channels,
                         format='S16_LE', periodsize=buffer_size)
    mic.start()
    return mic


def mic_props(mic):
    return {'name': getattr(mic, 'name', '?'),
            'device': getattr(mic, 'device_stable_ref', '?'),
            'sample_rate': getattr(mic, 'sample_rate', getattr(mic, 'rate', SR)),
            'channels': getattr(mic, 'channels', 1),
            'format': str(getattr(mic, 'format', '?')),
            'buffer_size': getattr(mic, 'buffer_size', getattr(mic, 'periodsize', '?'))}


# ---------- 발화 구간 검출 ----------
# ---------- Speech segment detection ----------
class Listener:
    """마이크를 별도 스레드에서 계속 읽고, 에너지 기반으로 발화 하나씩 잘라 준다.
    분석 중(pause)에 들어온 소리는 버린다 (보드가 한 번에 한 발화만 처리).
    Keep reading the mic on a separate thread and cut out one utterance at a time based on energy.
    Sound that arrives while analyzing (pause) is discarded (the board handles one utterance at a time)."""

    def __init__(self, mic, use_channel=1, start_ratio=3.0, end_ratio=2.0, min_level=0.003,
                 end_silence=0.7, min_speech=0.4, max_speech=7.0, pre_roll=0.3):
        self.mic = mic
        p = mic_props(mic)
        self.sr, self.nch = int(p['sample_rate']), int(p['channels'])
        self.ch = min(use_channel, self.nch - 1)
        self.start_ratio, self.end_ratio, self.min_level = start_ratio, end_ratio, min_level
        self.end_silence, self.min_speech, self.max_speech, self.pre_roll = end_silence, min_speech, max_speech, pre_roll
        self.noise = min_level / start_ratio
        self.q = queue.Queue(maxsize=2000)
        self._paused = threading.Event()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while True:
            try:
                for chunk in self.mic.stream():
                    if chunk is None or self._paused.is_set():
                        continue
                    try:
                        self.q.put_nowait(chunk)
                    except queue.Full:
                        pass
            except Exception as e:
                print('마이크 읽기 오류, 1초 뒤 다시 시도:', e, flush=True)
            time.sleep(1.0)

    def split(self, chunk):
        """(N, 채널) float32. 2채널 펌웨어면 0열=회의용 처리, 1열=ASR용
        (N, channels) float32. With 2-channel firmware, column 0 = conference processing, column 1 = ASR"""
        x = to_float(np.asarray(chunk)).reshape(-1, self.nch)
        if self.sr != SR:
            x = np.stack([resample(x[:, c], self.sr) for c in range(self.nch)], 1)
        return x

    def pause(self):
        self._paused.set()

    def resume(self):
        with self.q.mutex:
            self.q.queue.clear()
        self._paused.clear()

    def record(self, sec):
        """sec초 동안 모든 채널 녹음 -> (N, 채널)
        Record all channels for sec seconds -> (N, channels)"""
        self.resume()
        out, n = [], 0
        while n < sec * SR:
            try:
                x = self.split(self.q.get(timeout=3))
            except queue.Empty:
                raise RuntimeError('3초 동안 마이크 데이터가 없음: 연결·장치 이름 확인')
            out.append(x); n += len(x)
        return np.concatenate(out)[:int(sec * SR)]

    def calibrate(self, sec=1.0):
        x = self.record(sec)[:, self.ch]
        hop = 1024
        lv = [rms(x[i:i + hop]) for i in range(0, len(x) - hop + 1, hop)]
        self.noise = max(float(np.median(lv)) if lv else self.noise, 1e-5)
        return self.noise

    def next_utterance(self, timeout=None):
        """발화 하나(float32, 16kHz, 선택 채널)를 돌려준다. timeout초 안에 말이 없으면 None
        Return one utterance (float32, 16 kHz, selected channel). None if nobody speaks within timeout seconds"""
        self.resume()
        pre = collections.deque()
        pre_n = 0
        buf, in_speech, on, silence, voiced, total = [], False, 0, 0.0, 0.0, 0.0
        t0 = time.monotonic()
        while True:
            if timeout and not in_speech and time.monotonic() - t0 > timeout:
                return None
            try:
                x = self.split(self.q.get(timeout=0.5))[:, self.ch]
            except queue.Empty:
                continue
            d, lv = len(x) / SR, rms(x)
            if not in_speech:
                pre.append(x); pre_n += len(x)
                while pre_n - len(pre[0]) >= self.pre_roll * SR:
                    pre_n -= len(pre.popleft())
                if lv > max(self.noise * self.start_ratio, self.min_level):
                    on += 1
                    if on >= 2:   # 두 묶음(약 0.13초) 연속으로 크면 발화 시작 / Loud for two consecutive chunks (about 0.13 s) = speech starts
                        in_speech, buf = True, list(pre)
                        silence, voiced, total = 0.0, 2 * d, sum(len(b) for b in buf) / SR
                else:
                    on = 0
                    if lv < self.noise * self.start_ratio:   # 조용할 때만 잡음 크기를 천천히 따라감 / Slowly track the noise level only while quiet
                        self.noise = max(0.95 * self.noise + 0.05 * lv, 1e-5)
                continue
            buf.append(x); total += d
            if lv < max(self.noise * self.end_ratio, self.min_level * 0.7):
                silence += d
            else:
                silence, voiced = 0.0, voiced + d
            if silence >= self.end_silence or total >= self.max_speech:
                self.pause()
                if voiced < self.min_speech:   # 기침·딸깍 소리는 버림 / Discard coughs and clicks
                    in_speech, on, pre, pre_n = False, 0, collections.deque(), 0
                    self.resume()
                    continue
                return np.concatenate(buf).astype(np.float32)
