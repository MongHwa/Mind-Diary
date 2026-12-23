# UNO Q 실시간 음성 감정 인식 데모 + 음성 저널링
# UNO Q real-time speech emotion recognition demo + voice journaling
# ReSpeaker XVF3800(USB) -> 발화 검출 -> SenseVoice(STT) + TF-IDF 문장 감정 + 음성 감정(ONNX int8) -> 결합
# ReSpeaker XVF3800 (USB) -> speech detection -> SenseVoice (STT) + TF-IDF sentence emotion + voice emotion (ONNX int8) -> fusion
# -> 콘솔 출력 + LED 매트릭스(MCU) 표시. 파이프라인은 벤치마크와 같은 ser_pipeline.py를 그대로 쓴다.
# -> console output + LED matrix (MCU) display. The pipeline reuses the same ser_pipeline.py as the benchmark.
import os, sys, csv, glob, time, datetime
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from ser_pipeline import Pipeline, read_wav
from mic_input import (SR, rms, trim_silence, match_level, write_wav, list_devices,
                       open_microphone, mic_props, Listener)
from journal_mode import Journal
from calib_mode import Calib
from profile_mode import personal_shift
from arduino.app_utils import *

print("앱 시작")

# ===================== 설정 =====================
# ===================== Settings =====================
MODE = 'journal'        # 'check' 마이크 점검 -> 'calib' 보정 녹음 -> 'journal' 음성 저널링 (또는 'live', 'eval') / 'check' mic test -> 'calib' calibration recording -> 'journal' voice journaling (or 'live', 'eval')
MIC_DEVICE = None     # None = 첫 USB 마이크. 마이크가 여럿이면 check 출력의 장치 이름을 넣는다 (예: 'plughw:CARD=Array,DEV=0') / None = first USB mic. With several mics, use the device name from the check output (e.g. 'plughw:CARD=Array,DEV=0')
MIC_CHANNELS = 2      # XVF3800 기본 USB 펌웨어는 2채널 (0: 회의용 처리 출력, 1: ASR용 출력) / XVF3800 default USB firmware has 2 channels (0: conference-processed output, 1: ASR output)
USE_CHANNEL = 1       # check 결과를 보고 0 또는 1 선택 / Choose 0 or 1 after looking at the check result
LEVEL_MATCH = True    # 발화 크기를 학습 표본 평균에 맞춤 / Match utterance loudness to the training-sample average
SAVE_WAV = True       # recordings/ 폴더에 발화 wav와 log.csv 저장 (나중에 Colab에서 재분석) / Save utterance wavs and log.csv to recordings/ (for later re-analysis in Colab)
EVAL_FILE = 'demo_prompts.csv'   # eval 대본. 'samples/expected.csv'로 바꾸면 표본 재생 테스트 (samples/ 폴더가 있을 때만) / eval script. Change to 'samples/expected.csv' for the sample-playback test (only when the samples/ folder exists)
VAD = dict(start_ratio=3.0, end_ratio=2.0, min_level=0.003, end_silence=0.7,
           min_speech=0.4, max_speech=7.0, pre_roll=0.3)
# journal 모드: 말이 end_silence초 끊기면 한 구간, session_gap초 조용하면 기록 하나가 끝나고 요약
# journal mode: a pause of end_silence s ends a segment; session_gap s of silence ends the record and prints a summary
JOURNAL = dict(end_silence=0.8, max_speech=12.0, session_gap=20.0, session_max_min=10.0,
               max_windows=2,   # 구간당 음성 모델 4초 창 최대 개수 (0=전부). 2면 12초 구간 판정이 약 10초 / Max number of 4 s voice-model windows per segment (0 = all). With 2, a 12 s segment takes about 10 s
               end_phrases=('기록 끝', '일기 끝', '오늘은 여기까지'))   # 이 말을 하면 기록을 바로 끝내고 요약 / Saying this ends the record immediately and prints the summary
SER_MIN_GAIN = 0.05    # journal 음성 채널의 크기 보정 하한. 채널 0은 소리가 커서 0.25에서 막히면 음성이 중립으로 쏠렸음 / Lower limit of loudness scaling for the journal voice channel. Channel 0 is loud, so capping at 0.25 pushed voice results toward neutral
VOICE_OVERRIDE = 0.5   # journal: 문장이 중립인데 음성이 다른 감정을 이 확률 이상 확신하면 음성을 따름 (0이면 끔) / journal: if the sentence is neutral but the voice is at least this confident about another emotion, follow the voice (0 = off)
JOURNAL_CH = dict(vad=0, stt=1, ser=0)   # journal 모드 채널: 구간 나누기·음성 감정은 0(잡음 적고 억양이 살아 있음), / journal mode channels: segmentation and voice emotion use 0 (less noise, intonation preserved),
                                         # 받아쓰기는 1(음성 인식용 출력). 한 채널만 쓰려면 셋 다 같은 번호로
                                         # transcription uses 1 (ASR output). To use one channel only, set all three to the same number
END_FILE = 'END_ENTRY'            # 앱 python/ 폴더에 이 이름의 파일이 생기면 기록을 끝냄 (PC에서 ssh로 touch) / If a file with this name appears in the app's python/ folder, the record ends (touch it over ssh from a PC)
CALIB_FILE = 'calib_prompts.csv'   # calib 모드 대본 (id, set, emotion, text) / calib mode script (id, set, emotion, text)
CALIB_SPEAKER = 'C'               # calib 모드: 말하는 사람 이름 또는 이니셜 (사람마다 바꿔서 실행) / calib mode: speaker name or initials (change per person before running)
# 개인 보정 (journal): 처음 한 번 문장을 읽어 이 사람 목소리에 맞춘 음성 보정값을 저장하고 다음부터 다시 쓴다
# Personal calibration (journal): read sentences once at first use, save voice offsets tuned to this person's voice, and reuse them afterwards
#   'emotion' = 7감정 대표 문장을 그 감정으로 읽기 → 이 사람의 녹음이 맞게 판정되도록 감정별 보정값을 고름 (recordings/profile_<이름>_emotion.json)
#   'emotion' = read one representative sentence per emotion in that emotion -> pick per-emotion offsets so this person's recordings are classified correctly (recordings/profile_<name>_emotion.json)
#   'neutral' = 평범한 문장 5개를 차분히 읽기 → 데이터셋 화자의 평소(models/neutral_ref.json)에 맞춤 (recordings/profile_<이름>.json)
#   'neutral' = read 5 plain sentences calmly -> match the dataset speakers' baseline (models/neutral_ref.json) (recordings/profile_<name>.json)
USER_NAME = 'C'                   # 사용자 이름. 사람이 바뀌면 바꾼다 / User name. Change it when the person changes
PROFILE_TYPE = 'emotion'          # 'emotion' 또는 'neutral' / 'emotion' or 'neutral'
PROFILE_PER_EMOTION = 1           # emotion: 감정마다 읽을 문장 수 (1 = 7문장, 2 = 14문장으로 더 안정적, 최대 3) / emotion: sentences to read per emotion (1 = 7 sentences, 2 = 14 sentences, more stable; max 3)
PROFILE_REG = 0.01                # emotion: 보정값을 0 쪽으로 당기는 세기 (크게 = 보수적, 0.03 이상이면 거의 안 움직임) / emotion: strength pulling offsets toward 0 (larger = more conservative; 0.03 or more barely moves them)
PERSONAL_STRENGTH = 1.0           # 0 = 끔. emotion은 1.0 (보정값을 그대로), neutral은 0.5 권장 / 0 = off. Recommended: 1.0 for emotion (use offsets as is), 0.5 for neutral
PROFILE_REDO = False              # True면 문장을 다시 녹음 (모델·마이크·자리·사람이 바뀌었을 때). 녹음 후 False로 되돌림 / If True, record the sentences again (when the model, mic, place or person changes). Set back to False after recording
WEB_DASHBOARD = True              # journal: 웹 대시보드(web_bridge.py)에서 기록 시작·끝을 받음. False면 켜자마자 듣기 시작 / journal: receive record start/stop from the web dashboard (web_bridge.py). If False, start listening right after launch
# 개인 판정기 (journal): 대시보드에서 확인·수정한 구간으로 이 사람에게 맞는 음성·문장 결합을 보드에서 다시 학습
# Personal classifier (journal): retrain on the board the voice/sentence fusion that fits this person, using segments confirmed or corrected on the dashboard
PERSONAL_MODEL = True             # False면 지금 규칙(결합 가중치 + 음성 우선)만 사용 / If False, use only the current rule (fusion weight + voice override)
PM_MIN_LABELS = 30                # 확인 구간이 이만큼 쌓이면 학습 시작 / Start training once this many confirmed segments have accumulated
PM_RETRAIN_EVERY = 10             # 그 뒤로 새 확인 구간이 이만큼 늘 때마다 다시 학습 (최근 20%로 채점해 나을 때만 교체) / After that, retrain each time this many new confirmed segments are added (score on the latest 20% and replace only if better)
PM_REG = 0.05                     # 지금 규칙에서 멀어지는 것에 대한 벌점 (크게 = 보수적) / Penalty for moving away from the current rule (larger = more conservative)
# ================================================

KO = {'neu': '중립', 'cal': '중립', 'hap': '기쁨', 'sad': '슬픔', 'ang': '분노',
      'fea': '공포', 'dis': '혐오', 'sur': '놀람'}
ICON = {'neu': 0, 'cal': 0, 'hap': 1, 'sad': 2, 'ang': 3, 'fea': 4, 'dis': 5, 'sur': 6}
ICON_LISTEN, ICON_THINK = 7, 8
REC = os.path.join(BASE, 'recordings')
KST = datetime.timezone(datetime.timedelta(hours=9))   # 앱 컨테이너 시계는 UTC라서 한국 시간으로 고정 / The app container clock is UTC, so fix it to Korea time
os.makedirs(REC, exist_ok=True)

key = lambda lab: (lab or '')[:3].lower()
ko = lambda lab: KO.get(key(lab), lab or '-')
_led_warned = [False]


def show(idx):
    """MCU의 LED 매트릭스에 아이콘 표시 (스케치가 없거나 실패해도 데모는 계속)
    Show an icon on the MCU's LED matrix (the demo keeps running even if the sketch is missing or fails)"""
    try:
        Bridge.call('show_emotion', int(idx))
    except Exception as e:
        if not _led_warned[0]:
            print('LED 표시 실패 (sketch.ino 업로드 확인):', e, flush=True)
            _led_warned[0] = True


SAMPLE_RMS = 0.0286   # 테스트셋 표본 56개(학습과 같은 전처리)의 크기 중앙값. samples/ 폴더가 없을 때 사용 / Median loudness of the 56 test-set samples (same preprocessing as training). Used when there is no samples/ folder


def sample_level():
    """맞출 목표 크기: samples/ 폴더가 있으면 표본 wav의 크기(RMS) 중앙값, 없으면 SAMPLE_RMS
    Target loudness: median RMS of the sample wavs if the samples/ folder exists, otherwise SAMPLE_RMS"""
    lv = [rms(read_wav(f)) for f in glob.glob(os.path.join(BASE, 'samples', '*.wav'))]
    return float(np.median(lv)) if lv else SAMPLE_RMS


def prepare(y, min_gain=0.25):
    """마이크 발화 -> 학습 전처리와 같은 형태 (앞뒤 무음 제거 + 크기 맞춤)
    Mic utterance -> same form as training preprocessing (trim leading/trailing silence + match loudness)"""
    y = trim_silence(y, top_db=30)
    g = 1.0
    if LEVEL_MATCH:
        y, g = match_level(y, TARGET_RMS, min_gain=min_gain)
    return y, g


def analyze(y_raw):
    y, g = prepare(y_raw)
    if len(y) < 0.3 * SR:
        return None
    out = pipe(y)
    out.update(gain=g, dur=len(y) / SR, raw_rms=rms(y_raw))
    out['total'] = sum(out['times'].values())
    return out


def describe(out):
    top = np.argsort(out['probs'])[::-1][:3]
    tops = ' '.join(f"{ko(pipe.labels[i])} {out['probs'][i]:.2f}" for i in top)
    voice = ko(out['audio_label'])
    t = out['times']
    return (f"=> {ko(out['label'])}  [{tops}]\n"
            f"   문장 '{out['text']}' -> {ko(out['text_label'])} ({out['text_conf']:.2f}) | 음성 {voice}\n"
            f"   길이 {out['dur']:.1f}s · 크기 보정 x{out['gain']:.1f} · STT {t['stt']:.2f}s · 음성 {t['ser']:.2f}s · 합계 {out['total']:.2f}s")


def log(row):
    path = os.path.join(REC, 'log.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def save(y_raw, out, tag, expected=''):
    stamp = datetime.datetime.now(KST).strftime('%Y%m%d_%H%M%S')
    fname = f"{stamp}_{tag}_{key(out['label'])}.wav"
    if SAVE_WAV:
        write_wav(os.path.join(REC, fname), y_raw)
    row = {'time': stamp, 'mode': tag, 'file': fname if SAVE_WAV else '', 'expected': expected,
           'pred': out['label'], 'text': out['text'], 'text_label': out['text_label'],
           'text_conf': round(out['text_conf'], 4), 'audio_label': out['audio_label'] or '',
           'channel': USE_CHANNEL, 'gain': round(out['gain'], 2), 'dur': round(out['dur'], 2),
           'stt_s': round(out['times']['stt'], 3), 'ser_s': round(out['times']['ser'], 3),
           'total_s': round(out['total'], 3)}
    row.update({f'p_{l}': round(float(p), 4) for l, p in zip(pipe.labels, out['probs'])})
    log(row)


# ---------------- 시작: 모델·마이크 ----------------
# ---------------- Startup: models and mic ----------------
print('== 모델 불러오는 중 ...', flush=True)
pipe = Pipeline(os.path.join(BASE, 'models'), os.path.join(BASE, 'models', 'sensevoice'), threads=os.cpu_count() or 4)
TARGET_RMS = sample_level()
print(f'불러오기 {pipe.load_sec:.1f}초 · 감정 {pipe.labels} · 결합 가중치 w={pipe.w} · '
      f'목표 크기 {TARGET_RMS:.4f}', flush=True)
print('보이는 마이크:', list_devices(), flush=True)
mic = open_microphone(MIC_DEVICE, channels=MIC_CHANNELS)
print('연 마이크:', mic_props(mic), flush=True)
listener = Listener(mic, use_channel=USE_CHANNEL, **VAD)
print(f'사용 채널 {listener.ch} / 전체 {listener.nch}', flush=True)


# ---------------- MODE = 'check' ----------------
def check_round():
    show(ICON_THINK)
    print('\n== 마이크 점검: 2초 동안 조용히 있어 주세요', flush=True)
    quiet = listener.record(2.0)
    show(ICON_LISTEN)
    print('== 지금부터 4초 동안 평소 크기로 한 문장 말해 주세요 (예: "오늘 날씨가 정말 좋다")', flush=True)
    talk = listener.record(4.0)
    listener.pause()
    show(ICON_THINK)
    stamp = datetime.datetime.now(KST).strftime('%H%M%S')
    for c in range(talk.shape[1]):
        n, s = rms(quiet[:, c]), rms(talk[:, c])
        peak = float(np.abs(talk[:, c]).max())
        clip = float(np.mean(np.abs(talk[:, c]) > 0.99))
        snr = 20 * np.log10(max(s, 1e-6) / max(n, 1e-6))
        write_wav(os.path.join(REC, f'check_{stamp}_ch{c}.wav'), talk[:, c])
        print(f'[채널 {c}] 잡음 {n:.4f} · 말소리 {s:.4f} · 최대 {peak:.2f} · 클리핑 {clip:.1%} · '
              f'신호/잡음 {snr:.0f}dB · 표본 대비 크기 {s / TARGET_RMS:.2f}배', flush=True)
        out = analyze(talk[:, c])
        if out is None:
            print('   소리가 너무 작아 분석 안 함 (마이크 이름·채널 확인)', flush=True)
            continue
        print('  ', describe(out).replace('\n', '\n   '), flush=True)
    print(f'(wav 저장: recordings/check_{stamp}_ch*.wav)  받아쓰기가 더 정확하고 표본 대비 크기가 1배에 가까운 채널을 USE_CHANNEL로 고르세요 (채널 0은 잡음 제거가 강해 신호/잡음이 부풀려짐)', flush=True)
    show(ICON.get(key(out['label']), ICON_THINK) if out else ICON_THINK)
    time.sleep(3)


# ---------------- MODE = 'live' ----------------
count = [0]


def live_round():
    show(ICON_LISTEN)
    y = listener.next_utterance()
    show(ICON_THINK)
    t0 = time.perf_counter()
    out = analyze(y)
    if out is None:
        return
    count[0] += 1
    print(f'\n[{count[0]}] (발화 끝 -> 결과 {time.perf_counter() - t0:.2f}s)', describe(out), flush=True)
    show(ICON.get(key(out['label']), ICON_THINK))
    save(y, out, 'live')
    time.sleep(1.5)   # 결과 아이콘을 잠깐 보여준 뒤 다시 듣기 / Show the result icon briefly, then listen again


# ---------------- MODE = 'eval' ----------------
def macro_f1(y_true, y_pred, labels):
    f = []
    for l in labels:
        tp = sum(t == l and p == l for t, p in zip(y_true, y_pred))
        fp = sum(t != l and p == l for t, p in zip(y_true, y_pred))
        fn = sum(t == l and p != l for t, p in zip(y_true, y_pred))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None)
    f = [x for x in f if x is not None]
    return sum(f) / len(f) if f else 0.0


def run_eval():
    rows = list(csv.DictReader(open(os.path.join(BASE, EVAL_FILE), encoding='utf-8')))
    labs = [key(l) for l in pipe.labels]
    res = []
    print(f'\n== 대본 평가 {len(rows)}개 ({EVAL_FILE}). 안내가 나오면 말하거나 재생하세요. 15초 동안 소리가 없으면 건너뜀', flush=True)
    for n, r in enumerate(rows, 1):
        exp = key(r['label'])
        if r.get('file'):
            print(f"\n[{n}/{len(rows)}] PC에서 samples/{r['file']} 재생 (정답 {ko(exp)})", flush=True)
        else:
            print(f"\n[{n}/{len(rows)}] ({r.get('condition', '')}) '{r['text']}' 를 {ko(exp)} 목소리로", flush=True)
        show(ICON_LISTEN)
        y = listener.next_utterance(timeout=15)
        if y is None:
            print('   건너뜀', flush=True)
            continue
        show(ICON_THINK)
        out = analyze(y)
        if out is None:
            continue
        res.append({'cond_group': r.get('condition', 'replay' if r.get('file') else ''), 'exp': exp,
                    'fused': key(out['label']), 'text': key(out['text_label']),
                    'audio': key(out['audio_label']), 'colab': key(r.get('colab_pred', ''))})
        ok = 'O' if key(out['label']) == exp else 'X'
        print(f'   {ok} 정답 {ko(exp)} ', describe(out), flush=True)
        show(ICON.get(key(out['label']), ICON_THINK))
        save(y, out, 'eval', expected=r['label'])
        time.sleep(1.0)

    print('\n== 평가 요약 (우연 수준 1/7 = 0.143)', flush=True)
    groups = sorted({x['cond_group'] for x in res})
    for g in [None] + groups:
        sub = [x for x in res if g is None or x['cond_group'] == g]
        if not sub:
            continue
        name = '전체' if g is None else g
        acc = {k: np.mean([x[k] == x['exp'] for x in sub]) for k in ('fused', 'text', 'audio')}
        f1 = macro_f1([x['exp'] for x in sub], [x['fused'] for x in sub], sorted({x['exp'] for x in sub}))
        print(f"[{name}] {len(sub)}개 · 정확도 결합 {acc['fused']:.3f} · "
              f"문장만 {acc['text']:.3f} · 음성만 {acc['audio']:.3f} · 결합 macro-F1 {f1:.3f}", flush=True)
        if any(x['colab'] for x in sub):
            print(f"   Colab 예측과 일치 {np.mean([x['fused'] == x['colab'] for x in sub]):.1%} (표본 재생 테스트)", flush=True)
    print('혼동행렬 (행=정답, 열=결합 예측):', flush=True)
    print('      ' + ' '.join(f'{ko(l):>3}' for l in labs), flush=True)
    for t in labs:
        if any(x['exp'] == t for x in res):
            print(f'{ko(t):>4} ' + ' '.join(f"{sum(x['exp'] == t and x['fused'] == p for x in res):>4}" for p in labs), flush=True)
    print('결과 저장: recordings/log.csv', flush=True)


def idle():
    time.sleep(60)


def idle_short():
    """journal 모드: 1초마다 종료 파일 확인
    journal mode: check for the stop file every second"""
    f = os.path.join(BASE, END_FILE)
    if os.path.exists(f):
        try:
            os.remove(f)
        except OSError:
            pass
        print('== 종료 파일 확인, 기록을 마칩니다', flush=True)
        journal.request_end('file')
    time.sleep(1)


if MODE in ('journal', 'calib'):
    listener.ch = min(JOURNAL_CH['vad'], listener.nch - 1)   # 잡음 크기와 구간 나누기는 이 채널로 / Noise level and segmentation use this channel
    print(f"{MODE} 채널: 구간 나누기 {listener.ch} · 받아쓰기 {JOURNAL_CH['stt']} · 음성 감정 {JOURNAL_CH['ser']}", flush=True)
    noise = listener.calibrate(1.0)
    if MODE == 'journal':
        print(f'== 음성 저널링 시작 (잡음 크기 {noise:.4f}). 편하게 말하세요. '
              f"{JOURNAL['session_gap']:.0f}초 동안 조용하거나 '{JOURNAL['end_phrases'][0]}'라고 말하면 "
              f'기록 하나가 끝나고 요약이 나옵니다', flush=True)
        _stale = os.path.join(BASE, END_FILE)
        if os.path.exists(_stale):
            os.remove(_stale)   # 이전 실행에서 남은 종료 파일은 무시 / Ignore a stop file left over from a previous run
    journal = Journal(pipe, listener, prepare, REC, show, lambda lab: ICON.get(key(lab), ICON_THINK), ICON_LISTEN,
                      KST, USE_CHANNEL, min_speech=VAD['min_speech'], pre_roll=VAD['pre_roll'],
                      save_wav=SAVE_WAV, audio_bias_path=os.path.join(BASE, 'models', 'audio_bias.json'),
                      stt_ch=JOURNAL_CH['stt'], ser_ch=JOURNAL_CH['ser'], voice_override=VOICE_OVERRIDE,
                      prepare_ser=lambda y: prepare(y, min_gain=SER_MIN_GAIN),
                      **JOURNAL)
    if MODE == 'journal':
        # 웹 대시보드를 먼저 연결해서, 개인 보정 녹음 문장도 대시보드에 보냄 (profile_* 이벤트)
        # Connect the web dashboard first so personal calibration prompts are also sent to it (profile_* events)
        if WEB_DASHBOARD:
            from web_bridge import WebBridge, URL as _WEB_URL
            journal.web = WebBridge()
            journal.web.start(journal)
            print(f'== 웹 대시보드 연결: {_WEB_URL}', flush=True)
        # 개인 보정 (처음 한 번 또는 PROFILE_REDO = True일 때만 녹음)
        # Personal calibration (records only the first time or when PROFILE_REDO = True)
        _pf = f'profile_{USER_NAME}_emotion.json' if PROFILE_TYPE == 'emotion' else f'profile_{USER_NAME}.json'
        journal.personal = personal_shift(
            journal, os.path.join(BASE, 'models', 'neutral_ref.json'), os.path.join(REC, _pf),
            USER_NAME, PERSONAL_STRENGTH, PROFILE_REDO, show, ICON_LISTEN, ICON_THINK, KST,
            kind=PROFILE_TYPE, prompts_path=os.path.join(BASE, CALIB_FILE), per_emotion=PROFILE_PER_EMOTION, reg=PROFILE_REG)
        if journal.personal is not None:
            print('== 개인 보정 적용 중', flush=True)
        if PERSONAL_MODEL:
            journal.enable_personal_model(PM_REG, PM_MIN_LABELS, PM_RETRAIN_EVERY)
        if journal.web is not None:
            print('== 대시보드에서 기록을 시작하면 듣기 시작', flush=True)
        journal.start()
        App.run(user_loop=idle_short)
    else:
        print(f'== 보정 녹음 준비 (잡음 크기 {noise:.4f})', flush=True)
        Calib(journal, os.path.join(BASE, CALIB_FILE), REC, CALIB_SPEAKER, show,
              lambda lab: ICON.get(key(lab), ICON_THINK), ICON_LISTEN, ICON_THINK, KST).run()
        App.run(user_loop=idle)
elif MODE == 'eval':
    listener.calibrate(1.0)
    run_eval()
    App.run(user_loop=idle)
elif MODE == 'live':
    print(f'== 실시간 데모 시작 (잡음 크기 {listener.calibrate(1.0):.4f}). 말하면 감정을 표시합니다', flush=True)
    App.run(user_loop=live_round)
else:
    App.run(user_loop=check_round)
