"""
🎙️ ai_podcast_tts.py — AI Podcast TTS v2
    Coqui XTTS v2 · многоязычный · клонирование голоса · умные паузы

    Улучшения v2:
    - Читает pause_ms из JSON (из text_to_podcast_json.py)
    - Умное деление чанков: сохраняет пунктуацию → лучшая интонация
    - Вставляет тишину между чанками по запятым/точкам внутри сегмента
    - Прогресс-бар с оценкой времени
    - Очистка всех временных файлов
    - Нормализация + лёгкая компрессия аудио
    - Поддержка --resume (пропускает уже сгенерированные сегменты)
"""

import re
import json
import time
import torch
import argparse
import shutil
from pathlib import Path
from typing import Optional
from pydub import AudioSegment, effects
from TTS.api import TTS


# ─────────────────────────────────────────────
#  КОНФИГУРАЦИЯ
# ─────────────────────────────────────────────

OUTPUT_DIR  = Path("podcast_output")
SPEAKER_DIR = Path("speaker_voices")
MODEL_NAME  = "tts_models/multilingual/multi-dataset/xtts_v2"

# Паузы внутри сегмента по знаку препинания (при сборке чанков)
INTRA_PAUSE = {
    ".":  380,
    "!":  420,
    "?":  420,
    "…":  500,
    ";":  280,
    ":":  200,
    ",":  80,
    "—":  180,
}

LANG_MAP = {
    "ru": "ru", "en": "en", "de": "de", "fr": "fr",
    "es": "es", "zh-cn": "zh-cn", "ja": "ja", "ko": "ko",
    "pt": "pt", "it": "it", "pl": "pl", "nl": "nl",
    "tr": "tr", "ar": "ar", "cs": "cs", "hu": "hu",
}

EXAMPLE_SCRIPT = [
    {"lang": "ru", "text": "Привет! Добро пожаловать в подкаст по алгоритмам. Сегодня — сортировка слиянием.", "pause_ms": 700},
    {"lang": "en", "text": "Merge Sort is a classic divide-and-conquer algorithm with O(n log n) time complexity in all cases.", "pause_ms": 700},
    {"lang": "ru", "text": "Ключевая идея — разделяй и властвуй. Делим задачу пополам, сортируем каждую половину рекурсивно, затем сливаем.", "pause_ms": 700},
    {"lang": "en", "text": "The space complexity is O(n). That is the main trade-off compared to in-place algorithms like Quick Sort.", "pause_ms": 700},
    {"lang": "ru", "text": "Спасибо за прослушивание! До следующего выпуска.", "pause_ms": 1000},
]


# ─────────────────────────────────────────────
#  УТИЛИТЫ
# ─────────────────────────────────────────────

def format_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}м {s}с" if m else f"{s}с"

def progress_bar(current: int, total: int, width: int = 30) -> str:
    filled = int(width * current / max(total, 1))
    bar    = "█" * filled + "░" * (width - filled)
    pct    = 100 * current // max(total, 1)
    return f"[{bar}] {pct}% ({current}/{total})"


# ─────────────────────────────────────────────
#  УМНОЕ ДЕЛЕНИЕ НА ЧАНКИ
# ─────────────────────────────────────────────

def smart_chunk(text: str, max_chars: int = 220) -> list[tuple[str, int]]:
    """
    Делит текст на чанки <= max_chars.
    Возвращает список (chunk_text, pause_after_ms).
    Старается делить по предложениям, потом по запятым.
    Сохраняет знаки препинания в конце чанка для лучшей интонации XTTS.
    """
    if len(text) <= max_chars:
        ep = text.rstrip()[-1:] if text.rstrip() else "."
        return [(text, INTRA_PAUSE.get(ep, 0))]

    sentence_pattern = re.compile(r'(?<=[.!?…])\s+(?=[А-ЯЁA-Z"\d])')
    sents = sentence_pattern.split(text)

    chunks: list[tuple[str, int]] = []
    buf = ""

    for sent in sents:
        if len(buf) + len(sent) + 1 <= max_chars:
            buf = (buf + " " + sent).strip()
        else:
            if buf:
                ep = buf.rstrip()[-1:]
                chunks.append((buf, INTRA_PAUSE.get(ep, 200)))
            if len(sent) > max_chars:
                chunks.extend(_split_on_commas(sent, max_chars))
                buf = ""
            else:
                buf = sent
    if buf:
        ep = buf.rstrip()[-1:]
        chunks.append((buf, INTRA_PAUSE.get(ep, 0)))

    return chunks or [(text, 0)]


def _split_on_commas(text: str, max_chars: int) -> list[tuple[str, int]]:
    parts = re.split(r'(?<=[,;:])\s+', text)
    chunks, buf = [], ""
    for p in parts:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = (buf + " " + p).strip()
        else:
            if buf:
                ep = buf.rstrip()[-1:]
                chunks.append((buf, INTRA_PAUSE.get(ep, 100)))
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars):
                    piece = p[i:i+max_chars]
                    chunks.append((piece, 0))
                buf = ""
            else:
                buf = p
    if buf:
        ep = buf.rstrip()[-1:]
        chunks.append((buf, INTRA_PAUSE.get(ep, 0)))
    return chunks


# ─────────────────────────────────────────────
#  КЛАСС ПОДКАСТА
# ─────────────────────────────────────────────

class AlgoPodcastTTS:

    def __init__(self, use_gpu: bool = True):
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        print(f"\n🖥️  Устройство: {self.device.upper()}")
        if self.device == "cuda":
            name = torch.cuda.get_device_name(0)
            mem  = torch.cuda.get_device_properties(0).total_memory // (1024**3)
            print(f"   GPU: {name} ({mem} ГБ)")
        print(f"\n📦 Загрузка XTTS v2...\n")

        self.tts = TTS(MODEL_NAME, progress_bar=True).to(self.device)

        OUTPUT_DIR.mkdir(exist_ok=True)
        SPEAKER_DIR.mkdir(exist_ok=True)
        (OUTPUT_DIR / "segments").mkdir(exist_ok=True)

        self._speakers_cache: Optional[list] = None
        self._timings: list[float] = []

    # ── Список голосов ─────────────────────────
    def list_builtin_speakers(self) -> list[str]:
        if self._speakers_cache is None:
            try:
                mgr = self.tts.synthesizer.tts_model.speaker_manager
                self._speakers_cache = list(mgr.name_to_id.keys())
            except AttributeError:
                try:
                    self._speakers_cache = list(
                        self.tts.synthesizer.tts_model.speaker_manager.speakers.keys()
                    )
                except AttributeError:
                    self._speakers_cache = []
        return self._speakers_cache

    # ── Синтез одного сегмента ─────────────────
    def synthesize_segment(
        self,
        text:         str,
        lang:         str,
        out_path:     Path,
        speaker_wav:  Optional[str] = None,
        speaker_name: Optional[str] = None,
    ) -> AudioSegment:
        lang_code  = LANG_MAP.get(lang, lang)
        chunks     = smart_chunk(text, max_chars=220)
        pieces:    list[AudioSegment] = []
        tmp_files: list[Path] = []

        for idx, (chunk_text, pause_after) in enumerate(chunks):
            tmp = OUTPUT_DIR / "segments" / f"_tmp_{out_path.stem}_{idx}.wav"
            tmp_files.append(tmp)
            self._tts_call(chunk_text, lang_code, tmp, speaker_wav, speaker_name)
            audio = AudioSegment.from_wav(str(tmp))
            pieces.append(audio)
            if pause_after > 0 and idx < len(chunks) - 1:
                pieces.append(AudioSegment.silent(duration=pause_after))

        # Склейка
        combined = pieces[0]
        for p in pieces[1:]:
            combined += p

        for f in tmp_files:
            f.unlink(missing_ok=True)

        combined.export(str(out_path), format="wav")
        return combined

    def _tts_call(self, text, lang_code, out_path, speaker_wav, speaker_name):
        if speaker_wav:
            self.tts.tts_to_file(
                text=text, language=lang_code,
                speaker_wav=speaker_wav, file_path=str(out_path),
            )
        else:
            speaker = speaker_name or self._pick_speaker(lang_code)
            self.tts.tts_to_file(
                text=text, language=lang_code,
                speaker=speaker, file_path=str(out_path),
            )

    # ── Генерация полного подкаста ─────────────
    def generate_podcast(
        self,
        script:        list[dict],
        output_name:   str = "podcast",
        speaker_wav:   Optional[str] = None,
        speaker_name:  Optional[str] = None,
        default_pause: int = 650,
        intro_music:   Optional[str] = None,
        resume:        bool = False,
    ) -> Path:

        total   = len([s for s in script if s.get("text", "").strip()])
        done    = 0
        t_start = time.time()
        episode = AudioSegment.silent(duration=0)

        print(f"\n🎙️  Генерация подкаста  |  {total} сегментов\n")

        if intro_music and Path(intro_music).exists():
            print("🎵 Интро-музыка...")
            music   = AudioSegment.from_file(intro_music)
            music   = music[:8000].fade_out(2000)
            episode += music

        for idx, seg in enumerate(script):
            text     = seg.get("text", "").strip()
            lang     = seg.get("lang", "ru")
            pause_ms = seg.get("pause_ms", default_pause)
            seg_wav  = seg.get("speaker_wav", speaker_wav)

            if not text:
                continue

            seg_path = OUTPUT_DIR / "segments" / f"seg_{idx:03d}_{lang}.wav"

            if resume and seg_path.exists():
                print(f"   ⏭️  Пропуск {idx+1} (уже есть)")
                audio = AudioSegment.from_wav(str(seg_path))
            else:
                elapsed = time.time() - t_start
                eta_str = ""
                if done > 0:
                    eta     = (elapsed / done) * (total - done)
                    eta_str = f" | ETA ~{format_time(eta)}"

                print(f"\n{progress_bar(done, total)}{eta_str}")
                print(f"   📍 [{idx+1}/{total}] {lang} | ⏸ {pause_ms}ms | {len(text)} симв.")
                print(f"   💬 «{text[:80]}{'…' if len(text)>80 else ''}»")

                t0    = time.time()
                audio = self.synthesize_segment(
                    text=text, lang=lang, out_path=seg_path,
                    speaker_wav=seg_wav, speaker_name=speaker_name,
                )
                elapsed_seg = time.time() - t0
                self._timings.append(elapsed_seg)
                audio_dur = len(audio) / 1000
                rtf       = elapsed_seg / max(audio_dur, 0.01)
                print(f"   ✓ {audio_dur:.1f}с аудио за {elapsed_seg:.1f}с (RTF {rtf:.2f}x)")

            audio    = effects.normalize(audio, headroom=1.0)
            episode += audio
            episode += AudioSegment.silent(duration=pause_ms)
            done    += 1

        episode += AudioSegment.silent(duration=1200)

        print(f"\n{progress_bar(total, total)}")

        final_wav = OUTPUT_DIR / f"{output_name}.wav"
        final_mp3 = OUTPUT_DIR / f"{output_name}.mp3"

        episode.export(str(final_wav), format="wav")
        episode.export(
            str(final_mp3), format="mp3", bitrate="192k",
            tags={"title": output_name, "artist": "AI Podcast TTS", "album": "Алгоритмы"}
        )

        duration      = len(episode) / 1000
        total_elapsed = time.time() - t_start

        print(f"\n{'='*50}")
        print(f"  ✅ Готово!")
        print(f"  🎵 Длительность:    {format_time(duration)}")
        print(f"  ⏱️  Время генерации: {format_time(total_elapsed)}")
        print(f"  📁 WAV → {final_wav}")
        print(f"  📁 MP3 → {final_mp3}")
        print(f"{'='*50}\n")
        return final_mp3

    # ── Тест клонирования ─────────────────────
    def clone_voice_test(self, speaker_wav: str) -> None:
        OUTPUT_DIR.mkdir(exist_ok=True)
        (OUTPUT_DIR / "segments").mkdir(exist_ok=True)
        for lang, text in [
            ("ru", "Привет! Это тест клонирования голоса. Алгоритмы — это красиво."),
            ("en", "Hello! This is a voice cloning test. Quick sort runs in O of n log n on average."),
        ]:
            out = OUTPUT_DIR / f"clone_test_{lang}.wav"
            print(f"\n🧬 Тест [{lang}]...")
            self.synthesize_segment(text, lang, out, speaker_wav=speaker_wav)
            print(f"   Сохранено: {out}")

    def _pick_speaker(self, lang_code: str) -> Optional[str]:
        speakers = self.list_builtin_speakers()
        if not speakers:
            return None
        preferred = [s for s in speakers if lang_code.lower() in s.lower()]
        return preferred[0] if preferred else speakers[0]

    def cleanup_segments(self) -> None:
        seg_dir = OUTPUT_DIR / "segments"
        if seg_dir.exists():
            shutil.rmtree(seg_dir)
            seg_dir.mkdir(exist_ok=True)
        print("🧹 Временные сегменты удалены.")


# ─────────────────────────────────────────────
#  ЗАГРУЗКА JSON
# ─────────────────────────────────────────────

def load_script(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    langs = {}
    for seg in data:
        l = seg.get("lang", "?")
        langs[l] = langs.get(l, 0) + 1
    print(f"📄 Загружен: {path}  |  {len(data)} сегментов  |  языки: {langs}")
    return data


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="🎙️ AI Podcast TTS v2 — Coqui XTTS v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python text_to_podcast_json.py lecture.txt script.json --preview
  python ai_podcast_tts.py --script script.json --speaker-wav my_voice.wav
  python ai_podcast_tts.py --clone-test my_voice.wav
  python ai_podcast_tts.py --script script.json --speaker-wav voice.wav --resume
        """
    )
    parser.add_argument("--script",        type=str)
    parser.add_argument("--output",        type=str, default="algo_podcast")
    parser.add_argument("--speaker-wav",   type=str)
    parser.add_argument("--speaker-name",  type=str)
    parser.add_argument("--pause",         type=int, default=650)
    parser.add_argument("--music",         type=str)
    parser.add_argument("--no-gpu",        action="store_true")
    parser.add_argument("--list-speakers", action="store_true")
    parser.add_argument("--clone-test",    type=str)
    parser.add_argument("--resume",        action="store_true", help="Пропустить уже готовые сегменты")
    parser.add_argument("--cleanup",       action="store_true", help="Удалить временные сегменты после генерации")
    args = parser.parse_args()

    podcast = AlgoPodcastTTS(use_gpu=not args.no_gpu)

    if args.list_speakers:
        speakers = podcast.list_builtin_speakers()
        if speakers:
            print(f"\n🎤 Встроенные голоса ({len(speakers)} шт.):")
            for s in speakers:
                print(f"   • {s}")
        else:
            print("\n⚠️  XTTS v2 работает только с --speaker-wav (клонирование).")
        return

    if args.clone_test:
        podcast.clone_voice_test(args.clone_test)
        return

    script = load_script(args.script) if args.script else EXAMPLE_SCRIPT

    podcast.generate_podcast(
        script=script, output_name=args.output,
        speaker_wav=args.speaker_wav, speaker_name=args.speaker_name,
        default_pause=args.pause, intro_music=args.music, resume=args.resume,
    )

    if args.cleanup:
        podcast.cleanup_segments()


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"⏱️  Полное время: {format_time(time.time() - t0)}")