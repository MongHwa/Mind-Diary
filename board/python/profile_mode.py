# 개인 보정 (journal 모드 시작 때). 두 방식 중 하나:
# Personal calibration (at the start of journal mode). One of two methods:
#  - 'emotion' (기본): 7감정 대표 문장을 그 감정으로 읽게 하고, 이 사람의 녹음이 맞게 판정되도록 감정별 보정값을 직접 고른다.
#  - 'emotion' (default): have the user read one representative sentence per emotion in that emotion, and directly pick per-emotion offsets so this person's recordings are classified correctly.
#      판정할 때 음성 로그 확률에 그 보정값을 더한다. 저장: recordings/profile_<이름>_emotion.json (+ 녹음 recordings/profile/)
#      The offsets are added to the voice log probabilities at classification. Saved to recordings/profile_<name>_emotion.json (+ recordings in recordings/profile/)
#  - 'neutral': 평범한 문장 5개를 차분히 읽게 하고, 강도 × (데이터셋 중립 기준점 − 이 사람의 기준점)을 더한다.
#  - 'neutral': have the user read 5 plain sentences calmly, and add strength x (dataset neutral baseline - this person's baseline).
#      데이터셋 기준점: models/neutral_ref.json (Colab Step 13-7). 저장: recordings/profile_<이름>.json
#      Dataset baseline: models/neutral_ref.json (Colab Step 13-7). Saved to recordings/profile_<name>.json
import os, csv, json, time, datetime
import numpy as np
from mic_input import SR, write_wav
from journal_mode import KO
from calib_mode import capture

PROMPTS = ['오늘은 아침 아홉 시에 일어났어.', '점심은 학교 앞에서 김밥을 먹었어.', '지금은 집에서 책상 앞에 앉아 있어.',
           '내일은 오후에 수업이 두 개 있어.', '버스는 보통 십 분마다 와.']
MAX_SHIFT = 2.0      # 한 감정을 옮기는 최대 폭 (로그 확률). 기준 녹음이 잘못돼도 판정이 크게 망가지지 않게 / Max shift for one emotion (log probability), so a bad reference recording cannot break classification badly


def load_ref(path, labels):
    if not os.path.exists(path):
        return None
    j = json.load(open(path, encoding='utf-8'))
    assert j['labels'] == list(labels), f'{path}의 감정 순서가 모델과 다름'
    return np.array(j['ref_log'], np.float64)


def record_profile(journal, path, user, show, icon_listen, icon_think, kst, prompts=PROMPTS, min_ok=3):
    """기준 문장을 안내하고 녹음 → 보정 전 음성 확률 평균의 로그를 저장
    Prompt the reference sentences and record -> save the log of the mean uncalibrated voice probabilities"""
    j, labs = journal, journal.pipe.labels
    print(f'\n== 개인 기준 녹음 ({user}): 아래 문장을 평소처럼 차분하게 읽어 주세요. 감정을 넣지 않는 것이 중요합니다', flush=True)
    P, texts = [], []
    for k, s in enumerate(prompts, 1):
        print(f"[{k}/{len(prompts)}] '{s}'", flush=True)
        time.sleep(0.8)
        show(icon_listen)
        y2 = capture(j.lis, j.vad_ch)
        if y2 is None:
            print('   (말이 없어 건너뜀)', flush=True); continue
        show(icon_think)
        y, _ = j.prepare_ser(y2[:, j.ser_ch])
        if len(y) < 0.3 * SR:
            print('   (너무 짧아 건너뜀)', flush=True); continue
        pa, _ = j.ser_probs(y)                     # 보정 전 음성 확률 (데이터셋 보정·개인 보정 모두 적용 전) / Voice probabilities before calibration (before both dataset and personal calibration)
        P.append(pa)
        top = np.argsort(pa)[::-1][:2]
        print('   음성 ' + ' '.join(f'{KO.get(labs[i], labs[i])} {pa[i]:.2f}' for i in top), flush=True)
    if len(P) < min_ok:
        print(f'== 기준 녹음 실패: {len(P)}개만 녹음됨 (최소 {min_ok}개). 개인 보정 없이 진행합니다', flush=True)
        return None
    ref_user = np.log(np.mean(P, 0))
    json.dump({'user': user, 'labels': list(labs), 'ref_log': ref_user.round(5).tolist(), 'n': len(P),
               'time': datetime.datetime.now(kst).strftime('%Y%m%d_%H%M%S'), 'ser_ch': j.ser_ch},
              open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'== 기준 저장: {os.path.basename(path)} ({len(P)}개)', flush=True)
    return ref_user


def personal_shift(journal, ref_path, profile_path, user, strength, redo, show, icon_listen, icon_think, kst,
                   kind='emotion', prompts_path=None, per_emotion=1, reg=0.01):
    """journal에 적용할 개인 보정값(로그 확률에 더할 값)을 돌려줌. 쓸 수 없으면 None
    Return the personal offsets to apply in journal (values added to log probabilities). None if unusable"""
    labs = journal.pipe.labels
    if not strength:
        return None
    if kind == 'emotion':
        return emotion_shift(journal, profile_path, user, strength, redo, show, icon_listen, icon_think, kst,
                             prompts_path, per_emotion, reg)
    ref_pop = load_ref(ref_path, labs)
    if ref_pop is None:
        print(f'(개인 보정 꺼짐: {os.path.basename(ref_path)}이 없음. Colab Step 13-7 결과를 models/에 넣으세요)', flush=True)
        return None
    ref_user = None
    if os.path.exists(profile_path) and not redo:
        jp = json.load(open(profile_path, encoding='utf-8'))
        if jp['labels'] == list(labs):
            ref_user = np.array(jp['ref_log'])
            print(f"개인 기준 불러옴: {os.path.basename(profile_path)} ({jp['time']} 녹음, {jp['n']}개). "
                  f"다시 녹음하려면 PROFILE_REDO = True", flush=True)
    if ref_user is None:
        ref_user = record_profile(journal, profile_path, user, show, icon_listen, icon_think, kst)
        if ref_user is None:
            return None
    shift = np.clip(strength * (ref_pop - ref_user), -MAX_SHIFT, MAX_SHIFT)
    p_user, p_pop = np.exp(ref_user), np.exp(ref_pop)
    print('개인 보정 (강도 %.1f): 이 사람 평소 → 데이터셋 평소' % strength, flush=True)
    print('   ' + ' · '.join(f'{KO.get(l, l)} {u:.2f}→{p:.2f}' for l, u, p in zip(labs, p_user, p_pop)), flush=True)
    print('   음성 로그 확률에 더하는 값: ' + ', '.join(f'{KO.get(l, l)} {v:+.2f}' for l, v in zip(labs, shift)), flush=True)
    return shift


# ---------------- 'emotion': 7감정 대표 문장으로 감정별 보정값 고르기 ----------------
# ---------------- 'emotion': pick per-emotion offsets from 7 representative emotion sentences ----------------
ORDER = ['neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgust']


def emotion_prompts(path, labels, per_emotion):
    """calib_prompts.csv의 A_내용일치 대본에서 감정마다 per_emotion개. 감정을 섞어 한 바퀴씩
    per_emotion sentences per emotion from the A_내용일치 (content-matched) script in calib_prompts.csv, interleaving emotions one round at a time"""
    rows = [r for r in csv.DictReader(open(path, encoding='utf-8-sig')) if r['set'].startswith('A')]
    by = {l: [r for r in rows if r['emotion'] == l] for l in labels}
    miss = [l for l in labels if len(by[l]) < per_emotion]
    assert not miss, f'{path}에 대본이 모자란 감정: {miss} (감정마다 {per_emotion}개 필요)'
    order = [l for l in ORDER if l in labels] + [l for l in labels if l not in ORDER]
    return [by[l][k] for k in range(per_emotion) for l in order]


def fit_bias(LA, y, neu, reg=0.01, iters=1000, lr=1.0):
    """보정값만 학습하는 로지스틱 회귀: 평균 -log softmax(LA + b)[정답] + reg·|b|² 최소화 (중립은 0으로 고정, 볼록 문제)
    Logistic regression that learns only the offsets: minimize mean -log softmax(LA + b)[answer] + reg*|b|^2 (neutral fixed at 0, convex problem)"""
    n, K = LA.shape
    Y = np.zeros((n, K)); Y[np.arange(n), y] = 1
    b = np.zeros(K)
    for _ in range(iters):
        Z = LA + b; P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        g = (P - Y).mean(0) + 2 * reg * b
        g[neu] = 0
        b -= lr * g
    return np.clip(b, -MAX_SHIFT, MAX_SHIFT)


def _ev(journal, event, **kw):
    """웹 대시보드가 연결돼 있으면 보정 녹음 진행 상황을 보냄 (profile_start / profile_prompt / profile_heard / profile_done)
    If the web dashboard is connected, send calibration recording progress (profile_start / profile_prompt / profile_heard / profile_done)"""
    if getattr(journal, 'web', None) is not None:
        journal.web.send(event, **kw)


def record_emotion_profile(journal, path, user, show, icon_listen, icon_think, kst, prompts, reg):
    j, labs = journal, list(journal.pipe.labels)
    _ev(j, 'profile_start', user=user, total=len(prompts))
    rec_dir = os.path.join(os.path.dirname(path), 'profile'); os.makedirs(rec_dir, exist_ok=True)
    stamp = datetime.datetime.now(kst).strftime('%Y%m%d_%H%M%S')
    print(f'\n== 개인 보정 녹음 ({user}): 문장마다 [ ] 안의 감정을 실어서 평소 목소리로 읽어 주세요. '
          f'과장할 필요는 없고, 실제로 그 기분일 때처럼 말하면 됩니다', flush=True)
    S = []
    for k, r in enumerate(prompts, 1):
        lab = r['emotion']
        tryno = -1
        while True:                              # 성공할 때까지 같은 문장 안내 / Prompt the same sentence until it succeeds
            tryno += 1
            print(f"[{k}/{len(prompts)}] [{KO.get(lab, lab)}] '{r['text']}'" + (' (다시)' if tryno else ''), flush=True)
            _ev(j, 'profile_prompt', step=k, total=len(prompts), emotion=lab[:3], text=r['text'], retry=bool(tryno))
            time.sleep(1.5 if getattr(j, 'web', None) is not None else 0.8); show(icon_listen)
            y2 = capture(j.lis, j.vad_ch)
            if y2 is None:
                print('   (말이 없음)', flush=True)
                _ev(j, 'profile_heard', step=k, ok=False, reason='no_speech', will_retry=True); continue
            show(icon_think)
            y, _ = j.prepare_ser(y2[:, j.ser_ch])
            if len(y) < 0.3 * SR:
                print('   (너무 짧음)', flush=True)
                _ev(j, 'profile_heard', step=k, ok=False, reason='too_short', will_retry=True); continue
            pa, _ = j.ser_probs(y)                 # 보정 전 음성 확률 / Voice probabilities before calibration
            fname = f"{stamp}_{user}_{r['id']}.wav"
            write_wav(os.path.join(rec_dir, fname), y2[:, j.ser_ch])
            S.append({'id': r['id'], 'emotion': lab, 'text': r['text'], 'file': f'profile/{fname}',
                      'ar': [round(float(v), 5) for v in pa]})
            top = np.argsort(pa)[::-1][:2]
            print('   음성 ' + ' '.join(f'{KO.get(labs[i], labs[i])} {pa[i]:.2f}' for i in top), flush=True)
            _ev(j, 'profile_heard', step=k, ok=True, reason='', will_retry=False)
            break
    got = sorted({s['emotion'] for s in S})
    if len(S) < len(labs) or len(got) < len(labs):
        print(f'== 개인 보정 녹음 실패: {len(S)}개, 감정 {len(got)}종만 녹음됨. 개인 보정 없이 진행합니다', flush=True)
        _ev(j, 'profile_done', user=user, ok=False, recorded=True, n=len(S))
        return None
    b, report = fit_profile(S, labs, journal.audio_bias, reg)
    json.dump({'kind': 'emotion', 'user': user, 'labels': labs, 'bias': b.round(3).tolist(), 'reg': reg,
               'time': stamp, 'ser_ch': j.ser_ch, 'audio_bias_at_fit': journal.audio_bias.round(3).tolist(),
               **report, 'samples': S},
              open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'== 보정값 저장: {os.path.basename(path)} ({len(S)}개)', flush=True)
    _ev(j, 'profile_done', user=user, ok=True, recorded=True, n=len(S), acc_before=round(report['acc_before'], 3),
        acc_after=round(report['acc_after'], 3), acc_loo=round(report['acc_loo'], 3))
    return b


def fit_profile(S, labs, audio_bias, reg):
    """녹음으로 보정값을 고르고, 녹음 정확도(보정 전 / 보정 후 / 하나씩 빼고 고른 값으로 그 하나 판정)를 계산
    Pick offsets from the recordings and compute recording accuracy (before / after calibration / each one classified with offsets picked without it)"""
    neu = labs.index('neutral')
    LA = np.log(np.array([s['ar'] for s in S]) + 1e-9) + audio_bias    # 데이터셋 보정까지 적용한 상태에서 출발 / Start from the state with dataset calibration already applied
    y = np.array([labs.index(s['emotion']) for s in S])
    b = fit_bias(LA, y, neu, reg)
    loo = np.array([int((LA[i] + fit_bias(np.delete(LA, i, 0), np.delete(y, i), neu, reg)).argmax() == y[i])
                    for i in range(len(y))])
    rep = {'acc_before': float(np.mean(LA.argmax(1) == y)), 'acc_after': float(np.mean((LA + b).argmax(1) == y)),
           'acc_loo': float(loo.mean())}
    print(f"   음성 판정 정확도 (이 녹음 {len(y)}개): 보정 전 {rep['acc_before']:.0%} → 보정 후 {rep['acc_after']:.0%} "
          f"· 하나씩 빼고 확인 {rep['acc_loo']:.0%} (처음 듣는 문장에 가까운 값)", flush=True)
    print('   보정 전 판정: ' + ' '.join(f"{KO.get(s['emotion'], '')}→{KO.get(labs[int(p)], '')}"
                                    for s, p in zip(S, LA.argmax(1))), flush=True)
    if rep['acc_loo'] <= rep['acc_before']:
        print('   주의: 하나씩 빼고 확인한 정확도가 보정 전보다 높지 않음 → 새 문장에서는 효과가 작거나 한 감정으로 쏠릴 수 있음. '
              'PROFILE_PER_EMOTION = 2로 다시 녹음하거나 PERSONAL_STRENGTH를 0.5로 낮춰 보세요', flush=True)
    return b, rep


def emotion_shift(journal, path, user, strength, redo, show, icon_listen, icon_think, kst, prompts_path, per_emotion, reg):
    labs = list(journal.pipe.labels)
    b = None
    if os.path.exists(path) and not redo:
        jp = json.load(open(path, encoding='utf-8'))
        if jp.get('kind') == 'emotion' and jp['labels'] == labs:
            if np.allclose(jp.get('audio_bias_at_fit', 0), journal.audio_bias, atol=1e-3):
                b = np.array(jp['bias'])
            else:     # audio_bias.json이 바뀌었으면 저장된 녹음으로 다시 고름 (다시 녹음할 필요 없음) / If audio_bias.json changed, re-pick from the saved recordings (no need to record again)
                print('데이터셋 보정값이 바뀌어 저장된 녹음으로 보정값을 다시 고릅니다', flush=True)
                b, rep = fit_profile(jp['samples'], labs, journal.audio_bias, reg)
                jp.update({'bias': b.round(3).tolist(), 'audio_bias_at_fit': journal.audio_bias.round(3).tolist(), **rep})
                json.dump(jp, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print(f"개인 보정 불러옴: {os.path.basename(path)} ({jp['time']} 녹음, {len(jp['samples'])}개, "
                  f"하나씩 빼고 확인 {jp.get('acc_loo', 0):.0%}). 다시 녹음하려면 PROFILE_REDO = True", flush=True)
            _ev(journal, 'profile_done', user=user, ok=True, recorded=False, n=len(jp['samples']),
                acc_before=round(jp.get('acc_before', 0), 3), acc_after=round(jp.get('acc_after', 0), 3),
                acc_loo=round(jp.get('acc_loo', 0), 3))
    if b is None:
        b = record_emotion_profile(journal, path, user, show, icon_listen, icon_think, kst,
                                   emotion_prompts(prompts_path, labs, per_emotion), reg)
        if b is None:
            return None
    shift = np.clip(strength * b, -MAX_SHIFT, MAX_SHIFT)
    print('개인 보정 (감정 문장, 강도 %.1f) 음성 로그 확률에 더하는 값: ' % strength +
          ', '.join(f'{KO.get(l, l)} {v:+.2f}' for l, v in zip(labs, shift)), flush=True)
    return shift
