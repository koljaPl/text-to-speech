"""
🎙️ AI Podcast TTS — личный подкаст по алгоритмам
    Использует Coqui XTTS v2 — лучший локальный, бесплатный, многоязычный TTS
    Автор: ваш персональный AI-ассистент
"""

import os
import re
import json
import time
import torch
import argparse
from pathlib import Path
from typing import Optional
from pydub import AudioSegment
from TTS.api import TTS


# ─────────────────────────────────────────────
#  КОНФИГУРАЦИЯ
# ─────────────────────────────────────────────

OUTPUT_DIR   = Path("podcast_output")
SPEAKER_DIR  = Path("speaker_voices")   # WAV-файлы для клонирования голоса
MODEL_NAME   = "tts_models/multilingual/multi-dataset/xtts_v2"

# Соответствие языков → код XTTS
LANG_MAP = {
    "ru": "ru",   # Русский
    "en": "en",   # English
    "de": "de",   # Deutsch
    "fr": "fr",   # Français
    "es": "es",   # Español
    "zh": "zh-cn",# 中文
    "ja": "ja",   # 日本語
    "ko": "ko",   # 한국어
    "pt": "pt",   # Português
    "it": "it",   # Italiano
    "pl": "pl",   # Polski
    "nl": "nl",   # Nederlands
    "tr": "tr",   # Türkçe
    "ar": "ar",   # العربية
    "cs": "cs",   # Čeština
    "hu": "hu",   # Magyar
}

# Пример скрипта подкаста (многоязычный)
EXAMPLE_SCRIPT = [
    {
        "lang": "ru",
        "speaker": "host",
        "text": "Привет! Добро пожаловать в наш подкаст по алгоритмам. "
                "Сегодня мы разберём сортировку слиянием — один из самых элегантных алгоритмов в Computer Science."
    },
    {
        "lang": "en",
        "speaker": "host",
        "text": "Merge Sort is a classic divide-and-conquer algorithm. "
                "It splits the array in half, sorts each half recursively, and then merges them back together. "
                "The time complexity is O of n log n in all cases."
    },
    {
        "lang": "ru",
        "speaker": "host",
        "text": "Ключевая идея — разделяй и властвуй. "
                "Мы делим задачу пополам до тех пор, пока у нас не останутся массивы из одного элемента. "
                "Потом сливаем их обратно в правильном порядке."
    },
    {
        "lang": "en",
        "speaker": "host",
        "text": "The space complexity is O of n, which is the main trade-off compared to in-place algorithms like Quick Sort. "
                "But the guaranteed O of n log n performance makes it perfect for stable sorting requirements."
    },
    {
        "lang": "ru",
        "speaker": "host",
        "text": "Спасибо за прослушивание! До следующего выпуска."
    },
]

# ─────────────────────────────────────────────
#  КЛАСС ПОДКАСТА
# ─────────────────────────────────────────────

class AlgoPodcastTTS:
    def __init__(self, use_gpu: bool = True):
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        print(f"\n🖥️  Устройство: {self.device.upper()}")
        print(f"📦 Загрузка модели XTTS v2... (первый раз ~2 ГБ, может занять минуты)\n")

        self.tts = TTS(MODEL_NAME, progress_bar=True).to(self.device)

        OUTPUT_DIR.mkdir(exist_ok=True)
        SPEAKER_DIR.mkdir(exist_ok=True)

        # Кэш дефолтных голосов XTTS
        self._speakers_cache: Optional[list] = None

    # ── Список встроенных голосов ──────────────────
    def list_builtin_speakers(self) -> list[str]:
        if self._speakers_cache is None:
            try:
                # Новый API (TTS >= 0.22)
                mgr = self.tts.synthesizer.tts_model.speaker_manager
                self._speakers_cache = list(mgr.name_to_id.keys())
            except AttributeError:
                try:
                    self._speakers_cache = list(self.tts.synthesizer.tts_model.speaker_manager.speakers.keys())
                except AttributeError:
                    self._speakers_cache = []
        return self._speakers_cache

    # ── Синтез одного сегмента ─────────────────────
    def synthesize_segment(
        self,
        text: str,
        lang: str,
        out_path: Path,
        speaker_wav: Optional[str] = None,   # путь к WAV для клонирования
        speaker_name: Optional[str] = None,  # встроенный голос
    ) -> Path:
        lang_code = LANG_MAP.get(lang, lang)

        # Дробим длинный текст на предложения (XTTS лучше работает с кусками < 250 символов)
        chunks = self._split_text(text, max_chars=230)
        segments: list[AudioSegment] = []

        for i, chunk in enumerate(chunks):
            tmp_path = out_path.parent / f"_tmp_{out_path.stem}_{i}.wav"
            print(f"   🔊 [{lang_code}] «{chunk[:60]}{'…' if len(chunk)>60 else ''}»")

            if speaker_wav:
                self.tts.tts_to_file(
                    text=chunk,
                    language=lang_code,
                    speaker_wav=speaker_wav,
                    file_path=str(tmp_path),
                )
            else:
                speaker = speaker_name or self._pick_speaker(lang_code)
                self.tts.tts_to_file(
                    text=chunk,
                    language=lang_code,
                    speaker=speaker,
                    file_path=str(tmp_path),
                )

            segments.append(AudioSegment.from_wav(str(tmp_path)))
            tmp_path.unlink(missing_ok=True)

        # Соединяем куски без пауз
        combined = sum(segments[1:], segments[0])
        combined.export(str(out_path), format="wav")
        return out_path

    # ── Генерация полного подкаста ─────────────────
    def generate_podcast(
        self,
        script: list[dict],
        output_name: str = "podcast",
        speaker_wav: Optional[str] = None,
        speaker_name: Optional[str] = None,
        pause_between_ms: int = 700,
        intro_music: Optional[str] = None,
    ) -> Path:
        print("\n🎙️  Генерация подкаста...\n")
        episode_audio = AudioSegment.silent(duration=0)

        if intro_music and Path(intro_music).exists():
            print("🎵 Добавляем интро-музыку...")
            music = AudioSegment.from_file(intro_music)
            music = music[:8000].fade_out(2000)  # первые 8 сек с фейдом
            episode_audio += music

        for idx, segment in enumerate(script):
            text    = segment.get("text", "").strip()
            lang    = segment.get("lang", "ru")
            seg_spk = segment.get("speaker_wav", speaker_wav)

            if not text:
                continue

            print(f"\n📍 Сегмент {idx+1}/{len(script)} | Язык: {lang}")
            out_path = OUTPUT_DIR / f"seg_{idx:03d}_{lang}.wav"

            self.synthesize_segment(
                text=text,
                lang=lang,
                out_path=out_path,
                speaker_wav=seg_spk,
                speaker_name=speaker_name,
            )

            seg_audio = AudioSegment.from_wav(str(out_path))
            # Нормализация громкости
            seg_audio = seg_audio.normalize()
            episode_audio += seg_audio
            episode_audio += AudioSegment.silent(duration=pause_between_ms)

        # Финальная пауза
        episode_audio += AudioSegment.silent(duration=1000)

        final_wav = OUTPUT_DIR / f"{output_name}.wav"
        final_mp3 = OUTPUT_DIR / f"{output_name}.mp3"

        episode_audio.export(str(final_wav), format="wav")
        episode_audio.export(str(final_mp3), format="mp3", bitrate="192k",
                             tags={"title": output_name, "artist": "AI Podcast TTS"})

        duration = len(episode_audio) / 1000
        print(f"\n✅ Готово! Длительность: {duration:.1f} сек")
        print(f"   WAV → {final_wav}")
        print(f"   MP3 → {final_mp3}\n")
        return final_mp3

    # ── Клонирование голоса из своего WAV ──────────
    def clone_voice_from_file(
        self,
        text: str,
        lang: str,
        speaker_wav: str,
        output_name: str = "cloned_test",
    ) -> Path:
        """Тест клонирования: передаёт ваш WAV (3–30 сек, чистая речь) и синтезирует."""
        out = OUTPUT_DIR / f"{output_name}.wav"
        print(f"\n🧬 Клонирование голоса из: {speaker_wav}")
        return self.synthesize_segment(text, lang, out, speaker_wav=speaker_wav)

    # ── Утилиты ────────────────────────────────────
    @staticmethod
    def _split_text(text: str, max_chars: int = 230) -> list[str]:
        """Разбивает текст на куски по предложениям, не превышая max_chars."""
        sentences = re.split(r'(?<=[.!?…])\s+', text.strip())
        chunks, current = [], ""
        for sent in sentences:
            if len(current) + len(sent) + 1 <= max_chars:
                current = (current + " " + sent).strip()
            else:
                if current:
                    chunks.append(current)
                # Если одно предложение слишком длинное — режем по запятым
                if len(sent) > max_chars:
                    sub = re.split(r'(?<=,)\s+', sent)
                    buf = ""
                    for s in sub:
                        if len(buf) + len(s) <= max_chars:
                            buf = (buf + " " + s).strip()
                        else:
                            if buf:
                                chunks.append(buf)
                            buf = s
                    if buf:
                        chunks.append(buf)
                    current = ""
                else:
                    current = sent
        if current:
            chunks.append(current)
        return chunks or [text]

    def _pick_speaker(self, lang_code: str) -> str:
        """Выбирает подходящий встроенный голос для языка."""
        speakers = self.list_builtin_speakers()
        if not speakers:
            return None
        # Предпочитаем голоса с нужным языком в имени, иначе первый
        preferred = [s for s in speakers if lang_code.lower() in s.lower()]
        return preferred[0] if preferred else speakers[0]


# ─────────────────────────────────────────────
#  СКРИПТ-ЗАГРУЗЧИК ИЗ JSON
# ─────────────────────────────────────────────

def load_script_from_json(path: str) -> list[dict]:
    """
    Формат JSON:
    [
      {"lang": "ru", "speaker": "host", "text": "Привет!"},
      {"lang": "en", "speaker": "host", "text": "Hello!"}
    ]
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────
#  ТОЧКА ВХОДА
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="🎙️ AI Podcast TTS — Coqui XTTS v2")
    parser.add_argument("--script",       type=str, help="Путь к JSON-файлу со скриптом подкаста")
    parser.add_argument("--output",       type=str, default="algo_podcast", help="Имя выходного файла")
    parser.add_argument("--speaker-wav",  type=str, help="WAV-файл для клонирования голоса (3–30 сек)")
    parser.add_argument("--speaker-name", type=str, help="Встроенный голос XTTS (напр. 'Claribel Dervla')")
    parser.add_argument("--pause",        type=int, default=700, help="Пауза между сегментами (мс)")
    parser.add_argument("--music",        type=str, help="Фоновая музыка (WAV/MP3) для интро")
    parser.add_argument("--no-gpu",       action="store_true", help="Принудительно CPU")
    parser.add_argument("--list-speakers",action="store_true", help="Показать доступные голоса")
    parser.add_argument("--clone-test",   type=str, help="Тест клонирования: путь к WAV")
    args = parser.parse_args()

    podcast = AlgoPodcastTTS(use_gpu=not args.no_gpu)

    if args.list_speakers:
        speakers = podcast.list_builtin_speakers()
        print("\n🎤 Доступные встроенные голоса XTTS v2:")
        for s in speakers:
            print(f"   • {s}")
        return

    if args.clone_test:
        podcast.clone_voice_from_file(
            text="Привет! Это тест клонирования голоса с помощью XTTS v2.",
            lang="ru",
            speaker_wav=args.clone_test,
            output_name="clone_test_ru",
        )
        podcast.clone_voice_from_file(
            text="Hello! This is a voice cloning test with XTTS v2.",
            lang="en",
            speaker_wav=args.clone_test,
            output_name="clone_test_en",
        )
        return

    # Загружаем скрипт
    script = load_script_from_json(args.script) if args.script else EXAMPLE_SCRIPT

    podcast.generate_podcast(
        script=script,
        output_name=args.output,
        speaker_wav=args.speaker_wav,
        speaker_name=args.speaker_name,
        pause_between_ms=args.pause,
        intro_music=args.music,
    )


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"⏱️  Общее время: {(time.time()-start):.1f} сек")