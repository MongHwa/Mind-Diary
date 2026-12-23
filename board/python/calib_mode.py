# 보정 녹음 모드: 감정을 정해 둔 대본을 한 줄씩 띄우고, 그 감정으로 말한 음성을 녹음·판정해 정답과 함께 기록한다.
# Calibration recording mode: show a script with preset emotions line by line, record and classify speech in that emotion, and log it with the answer.
# 이 기록(calib_log.csv)으로 PC/Colab의 calib_fit.py가 "이 마이크·이 사람" 기준 음성 보정값(audio_bias.json)을 고른다.
# From this log (calib_log.csv), calib_fit.py on a PC/Colab picks voice offsets (audio_bias.json) for "this mic and this person".
# 판정 방식은 journal 모드와 같다 (같은 Journal 객체의 전처리·채널·판정을 그대로 씀).
# Classification is the same as journal mode (reuses the same Journal object's preprocessing, channels and classification).
import os, csv, time, queue, datetime
import numpy as np
from mic_input import SR, rms, write_wav
from journal_mode import KO


def load_prompts(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    need = {'id', 'set', 'emotion', 'text'}
    assert rows and need <= set(rows[0]), f'{path}: 열 {sorted(need)} 이 필요합니다'
    return rows


def capture(lis, vad_ch, start_timeout=15.0, end_silence=0.8, max_speech=12.0, pre_roll=0.3, min_speech=0.4):
    """발화 하나를 모든 채널로 녹음 -> (샘플 수, 채널 수). 시간 안에 말이 없으면 None
    Record one utterance on all channels -> (samples, channels). None if nobody speaks in time"""
    lis.resume()
    pre, pre_n, buf, on = [], 0, [], 0
    in_speech, silence, voiced, n_tot = False, 0.0, 0.0, 0
    t_wait = time.time()
    while True:
        try:
            x2 = lis.split(lis.q.get(timeout=3))
        except queue.Empty:
            raise RuntimeError('3초 동안 마이크 데이터가 없음: 연결·장치 이름 확인')
        x = x2[:, vad_ch]; n, d, lv = len(x), len(x) / SR, rms(x)
        if not in_speech:
            pre.append(x2); pre_n += n
            while pre and pre_n - len(pre[0]) >= pre_roll * SR:
                pre_n -= len(pre.pop(0))
            if lv > max(lis.noise * lis.start_ratio, lis.min_level):
                on += 1
                if on >= 2:
                    in_speech, buf, n_tot = True, list(pre), pre_n
                    silence, voiced = 0.0, 2 * d
            else:
                on = 0
                if lv < lis.noise * lis.start_ratio:
                    lis.noise = max(0.95 * lis.noise + 0.05 * lv, 1e-5)
                if time.time() - t_wait > start_timeout:
                    lis.pause(); return None
            continue
        buf.append(x2); n_tot += n
        if lv < max(lis.noise * lis.end_ratio, lis.min_level * 0.7):
            silence += d
        else:
            silence, voiced = 0.0, voiced + d
        if silence >= end_silence or n_tot / SR >= max_speech:
            lis.pause()
            if voiced < min_speech:              # 기침·딸깍 소리 -> 다시 듣기 / Cough or click -> listen again
                return capture(lis, vad_ch, start_timeout, end_silence, max_speech, pre_roll, min_speech)
            return np.concatenate(buf).astype(np.float32)


class Calib:
    def __init__(self, journal, prompts_path, rec_dir, speaker, show, icon_of, icon_listen, icon_think, kst):
        self.j, self.prompts = journal, load_prompts(prompts_path)
        self.speaker = speaker
        self.show, self.icon_of, self.icon_listen, self.icon_think, self.kst = show, icon_of, icon_listen, icon_think, kst
        self.dir = os.path.join(rec_dir, 'calib'); os.makedirs(self.dir, exist_ok=True)
        self.log_path = os.path.join(rec_dir, 'calib_log.csv')
        labs = journal.pipe.labels
        bad = sorted({p['emotion'] for p in self.prompts} - set(labs))
        assert not bad, f'대본의 감정 이름 {bad} 가 모델 감정 {labs} 에 없습니다'

    def run(self):
        P, labs, j = self.prompts, self.j.pipe.labels, self.j
        stamp = datetime.datetime.now(self.kst).strftime('%Y%m%d_%H%M%S')
        print(f'== 보정 녹음 시작: 말하는 사람 {self.speaker} · 대본 {len(P)}개 · '
              f'채널 구간 {j.vad_ch} / 받아쓰기 {j.stt_ch} / 음성 {j.ser_ch}', flush=True)
        print('   안내가 나오고 LED에 소리 막대가 뜨면, 적힌 문장을 [ ] 안의 감정으로 말하세요. '
              '15초 동안 말이 없으면 그 대본은 건너뜁니다.', flush=True)
        done = []
        for k, p in enumerate(P, 1):
            exp = p['emotion']
            print(f"\n[{k}/{len(P)}] ({p['set']}) [{KO.get(exp, exp)}]  '{p['text']}'", flush=True)
            time.sleep(1.0)
            self.show(self.icon_listen)
            y2 = capture(j.lis, j.vad_ch)
            if y2 is None:
                print('   (말이 없어 건너뜀)', flush=True); continue
            self.show(self.icon_think)
            raw_stt, raw_ser = y2[:, j.stt_ch], y2[:, j.ser_ch]
            y_stt, g_stt = j.prepare(raw_stt)
            y, g = j.prepare_ser(raw_ser)
            if len(y) < 0.3 * SR:
                y, g = y_stt, g_stt
            if len(y) < 0.3 * SR:
                print('   (너무 짧아 건너뜀)', flush=True); continue
            t0 = time.perf_counter(); text = j.pipe.stt_text(y_stt) if len(y_stt) >= 0.3 * SR else ''
            out = j.judge(y, text, time.perf_counter() - t0)
            clip = float(np.mean(np.abs(raw_ser) >= 0.98))
            ok = lambda lab: 'O' if lab == exp else 'X'
            fname = f"{stamp}_{self.speaker}_{p['id']}.wav"
            write_wav(os.path.join(self.dir, fname), raw_stt)
            if j.ser_ch != j.stt_ch:
                write_wav(os.path.join(self.dir, fname[:-4] + f'_ch{j.ser_ch}.wav'), raw_ser)
            araw = out['audio_probs_raw']
            row = {'time': datetime.datetime.now(self.kst).strftime('%Y%m%d_%H%M%S'), 'mode': 'calib',
                   'speaker': self.speaker, 'session': stamp, 'prompt_id': p['id'], 'set': p['set'],
                   'prompt': p['text'], 'expected': exp, 'file': f'calib/{fname}',
                   'pred': out['label'], 'text': out['text'], 'text_label': out['text_label'],
                   'audio_label': out['audio_label'], 'audio_label_raw': labs[int(araw.argmax())],
                   'voice_override': int(out['override']), 'gain': round(g, 2), 'gain_stt': round(g_stt, 2),
                   'clip_ser': round(clip, 4), 'raw_rms_ser': round(rms(raw_ser), 4), 'dur': round(len(y) / SR, 2),
                   'stt_s': round(out['stt_s'], 3), 'ser_s': round(out['ser_s'], 3), 'n_win': out['n_win'],
                   'stt_ch': j.stt_ch, 'ser_ch': j.ser_ch, 'vad_ch': j.vad_ch, 'fusion_weight': j.w}
            row.update({f'p_{l}': round(float(v), 4) for l, v in zip(labs, out['probs'])})        # 최종 확률 / Final probabilities
            row.update({f'a_{l}': round(float(v), 4) for l, v in zip(labs, out['audio_probs'])})  # 음성 (보정 적용) / Voice (calibrated)
            row.update({f'ar_{l}': round(float(v), 4) for l, v in zip(labs, araw)})               # 음성 (보정 전) / Voice (before calibration)
            row.update({f't_{l}': round(float(v), 4) for l, v in zip(labs, out['text_probs'])})  # 문장 / Sentence
            j._append(self.log_path, row)
            done.append(row)
            ai = np.argsort(out['audio_probs'])[::-1][:2]
            atop = ' '.join(f"{KO.get(labs[i], '')} {out['audio_probs'][i]:.2f}" for i in ai)
            print(f"   {ok(out['label'])} 최종 {KO.get(out['label'], '')}{' (음성 우선)' if out['override'] else ''} · "
                  f"{ok(out['audio_label'])} 음성 {atop} · {ok(out['text_label'])} 문장 {KO.get(out['text_label'], '-')} "
                  f"'{out['text']}' (크기 x{g:.2f}{' 클리핑 %.1f%%' % (clip * 100) if clip > 0.001 else ''})", flush=True)
            self.show(self.icon_of(out['label']))
            time.sleep(1.0)
        self.summarize(done)

    def summarize(self, rows):
        print('\n== 보정 녹음 요약', flush=True)
        if not rows:
            print('   기록된 발화가 없습니다.'); return
        labs = self.j.pipe.labels
        exp = np.array([r['expected'] for r in rows])
        acc = lambda key: float(np.mean([r[key] == r['expected'] for r in rows]))
        print(f"   발화 {len(rows)}개 · 정확도: 최종 {acc('pred'):.2f} · 음성 {acc('audio_label'):.2f} "
              f"(보정 전 {acc('audio_label_raw'):.2f}) · 문장 {acc('text_label'):.2f} · 우연 수준 {1 / len(labs):.2f}")
        neu = float(np.mean([r['audio_label'] == 'neutral' for r in rows]))
        print(f"   음성이 중립으로 판정한 비율 {neu:.2f} (대본의 중립 비율 {float(np.mean(exp == 'neutral')):.2f})")
        print('   감정별 음성 정답 수 (정답/발화):  ' + ' · '.join(
            f"{KO.get(l, l)} {sum(r['audio_label'] == l for r in rows if r['expected'] == l)}/{int((exp == l).sum())}"
            for l in labs if (exp == l).any()))
        print(f'   저장: {self.log_path}  (calib_fit.py로 보정값 계산)', flush=True)
