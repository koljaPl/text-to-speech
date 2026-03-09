"""
📝 text_to_podcast_json.py
    Умный конвертер: обычный текст → JSON-скрипт для AI подкаста

    Что умеет:
    - Определяет язык каждого предложения (langdetect)
    - Группирует последовательные предложения одного языка
    - Добавляет паузы по пунктуации (. ! ? … — , : ;)
    - Не ломает аббревиатуры (Dr. Mr. т.д. и др. и т.п. O(n) etc.)
    - Очищает текст от лишнего (двойные пробелы, мусор)
    - Сохраняет JSON готовый для ai_podcast_tts.py

    Установка:
        pip install langdetect

    Использование:
        python text_to_podcast_json.py input.txt output.json
        python text_to_podcast_json.py --text "Привет. Hello world." output.json
        python text_to_podcast_json.py input.txt output.json --preview
        python text_to_podcast_json.py input.txt output.json --min-chars 60
"""

import re
import sys
import json
import argparse
from dataclasses import dataclass, asdict
from typing import Optional

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    print("⚠️  langdetect не установлен. Запусти: pip install langdetect")
    print("   Без него язык определяться не будет (будет 'ru' по умолчанию)\n")


# ─────────────────────────────────────────────
#  КОНСТАНТЫ
# ─────────────────────────────────────────────

# Паузы в миллисекундах по типу знака завершения предложения
PAUSE_MAP = {
    ".":  650,   # обычная точка
    "!":  750,   # восклицание — чуть длиннее
    "?":  750,   # вопрос
    "…":  800,   # многоточие — длинная пауза
    "—":  400,   # тире (внутри предложения)
    ":":  350,   # двоеточие
    ";":  500,   # точка с запятой
    ",":  200,   # запятая (минимальная)
    "\"": 0,

}

def pause_for(punct: str) -> int:
    return PAUSE_MAP.get(punct, 600)

# Аббревиатуры, после которых НЕ нужно разделять предложения
ABBREVIATIONS = {
    # Русские
    "т.д", "т.п", "и др", "и т", "т.е", "напр", "см", "ср", "стр", "рис",
    "д-р", "проф", "акад", "им", "пр", "ул", "пл", "обл", "р-н",
    # Английские
    "Dr", "Mr", "Mrs", "Ms", "Prof", "Sr", "Jr", "vs", "etc", "Fig",
    "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
    "U.S", "U.K", "E.U", "Ph.D", "M.D", "B.Sc", "M.Sc",
    # Алгоритмические / технические
    "O", "Θ", "Ω", "No", "Vol", "p", "pp", "ed", "eds",
}

# Поддерживаемые языки XTTS v2
SUPPORTED_LANGS = {
    "ru", "en", "de", "fr", "es", "zh-cn", "ja", "ko",
    "pt", "it", "pl", "nl", "tr", "ar", "cs", "hu",
}

# Карта langdetect → XTTS коды
LANG_NORMALIZE = {
    "zh-cn": "zh-cn",
    "zh-tw": "zh-cn",
    "zh":    "zh-cn",
}


# ─────────────────────────────────────────────
#  ДАТАКЛАСС СЕГМЕНТА
# ─────────────────────────────────────────────

@dataclass
class PodcastSegment:
    lang:      str
    text:      str
    pause_ms:  int   = 650   # пауза ПОСЛЕ этого сегмента
    speaker:   str   = "host"

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────
#  УМНЫЙ СПЛИТТЕР ТЕКСТА
# ─────────────────────────────────────────────

class SmartTextSplitter:
    def __init__(
        self,
        default_lang:   str = "ru",
        min_chars:      int = 40,     # минимальная длина сегмента
        max_chars:      int = 400,    # максимальная (потом XTTS сам дробит внутри)
        merge_same_lang: bool = True, # объединять соседние предложения одного языка
    ):
        self.default_lang    = default_lang
        self.min_chars       = min_chars
        self.max_chars       = max_chars
        self.merge_same_lang = merge_same_lang

    # ── Публичный метод ────────────────────────
    def convert(self, raw_text: str) -> list[PodcastSegment]:
        text    = self._clean(raw_text)
        sents   = self._split_sentences(text)
        tagged  = self._tag_languages(sents)
        merged  = self._merge_by_lang(tagged) if self.merge_same_lang else tagged
        return merged

    # ── 1. Очистка текста ──────────────────────
    @staticmethod
    def _clean(text: str) -> str:
        # Убираем Windows-переносы
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Несколько пустых строк → одна
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Двойные пробелы
        text = re.sub(r'[ \t]{2,}', ' ', text)
        # Пробелы перед знаками пунктуации
        text = re.sub(r' +([.,!?;:])', r'\1', text)
        # Нормализация кавычек
        text = text.replace('«', '"').replace('»', '"')
        text = text.replace('\u201c', '"').replace('\u201d', '"')
        # Нормализация тире
        text = text.replace('\u2013', '—').replace('\u2014', '—')
        # Нормализация многоточий
        text = text.replace('...', '…')
        return text.strip()

    # ── 2. Умное деление на предложения ────────
    def _split_sentences(self, text: str) -> list[tuple[str, str]]:
        """
        Возвращает список (sentence_text, ending_punct).
        Не разбивает на аббревиатурах и внутри скобок.
        """
        # Заменяем аббревиатуры временными маркерами
        protected = text
        placeholders = {}
        for abbr in sorted(ABBREVIATIONS, key=len, reverse=True):
            pattern = re.escape(abbr) + r'\.'
            marker  = f"__ABBR{len(placeholders)}__"
            if re.search(pattern, protected):
                protected = re.sub(pattern, marker, protected)
                placeholders[marker] = abbr + "."

        # Также защищаем числа с точкой (1. 2. пункты списков) если после них нет заглавной
        protected = re.sub(
            r'(\d+)\.\s+(?=[а-яёa-z])',
            lambda m: m.group(0).replace('.', '__DOT__'),
            protected
        )

        # Разбиваем по концу предложения
        # Ищем: [.!?…] + пробел/перенос + (заглавная или кавычка или цифра)
        raw_parts = re.split(
            r'(?<=[.!?…])(?=\s+[А-ЯЁA-Z"\d]|\s*\n)',
            protected
        )

        results = []
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            # Восстанавливаем аббревиатуры
            for marker, original in placeholders.items():
                part = part.replace(marker, original)
            part = part.replace('__DOT__', '.')

            # Определяем финальный знак препинания
            ending = self._ending_punct(part)
            results.append((part, ending))

        # Дополнительно разбиваем очень длинные куски по ; и —
        final = []
        for sent, ending in results:
            if len(sent) > self.max_chars:
                sub = self._split_on_secondary(sent)
                for i, s in enumerate(sub):
                    e = self._ending_punct(s) if i < len(sub)-1 else ending
                    final.append((s, e))
            else:
                final.append((sent, ending))

        return final

    @staticmethod
    def _ending_punct(text: str) -> str:
        stripped = text.rstrip()
        if not stripped:
            return "."
        last = stripped[-1]
        if last in ".!?…,:;—":
            return last
        return "."

    @staticmethod
    def _split_on_secondary(text: str, max_chars: int = 400) -> list[str]:
        """Разбивает длинное предложение по ; : — если оно слишком длинное."""
        parts = re.split(r'(?<=[;:—])\s+', text)
        chunks, buf = [], ""
        for p in parts:
            if len(buf) + len(p) + 1 <= max_chars:
                buf = (buf + " " + p).strip()
            else:
                if buf:
                    chunks.append(buf)
                buf = p
        if buf:
            chunks.append(buf)
        return chunks or [text]

    # ── 3. Определение языка ───────────────────
    def _detect_lang(self, text: str) -> str:
        if not LANGDETECT_AVAILABLE:
            return self.default_lang
        # Убираем код и спецсимволы перед детектом
        clean = re.sub(r'O\([^)]+\)|[<>{}\[\]\\|#@~`^]', '', text)
        clean = clean.strip()
        if len(clean) < 10:
            return self.default_lang
        try:
            detected = detect(clean)
            # Нормализуем код
            normalized = LANG_NORMALIZE.get(detected, detected)
            # Проверяем поддержку
            if normalized not in SUPPORTED_LANGS:
                return self.default_lang
            return normalized
        except LangDetectException:
            return self.default_lang

    def _tag_languages(self, sentences: list[tuple[str, str]]) -> list[PodcastSegment]:
        segments = []
        for text, ending in sentences:
            if len(text.strip()) < 3:
                continue
            lang     = self._detect_lang(text)
            pause_ms = pause_for(ending)
            segments.append(PodcastSegment(lang=lang, text=text.strip(), pause_ms=pause_ms))
        return segments

    # ── 4. Объединение соседних одного языка ───
    def _merge_by_lang(self, segments: list[PodcastSegment]) -> list[PodcastSegment]:
        if not segments:
            return []

        merged = []
        current = segments[0]

        for nxt in segments[1:]:
            same_lang    = nxt.lang == current.lang
            would_be_len = len(current.text) + 1 + len(nxt.text)
            fits          = would_be_len <= self.max_chars

            if same_lang and fits:
                # Объединяем: пауза нового становится паузой объединённого
                current = PodcastSegment(
                    lang     = current.lang,
                    text     = current.text + " " + nxt.text,
                    pause_ms = nxt.pause_ms,
                    speaker  = current.speaker,
                )
            else:
                merged.append(current)
                current = nxt

        merged.append(current)

        # Убираем слишком короткие осколки (объединяем с соседом)
        return self._fix_short_segments(merged)

    def _fix_short_segments(self, segments: list[PodcastSegment]) -> list[PodcastSegment]:
        """Приклеивает короткие сегменты к соседу того же языка."""
        if len(segments) <= 1:
            return segments

        result = []
        i = 0
        while i < len(segments):
            seg = segments[i]
            is_short = len(seg.text) < self.min_chars

            if is_short and i + 1 < len(segments):
                nxt = segments[i + 1]
                if nxt.lang == seg.lang:
                    # Клеим вперёд
                    segments[i + 1] = PodcastSegment(
                        lang     = nxt.lang,
                        text     = seg.text + " " + nxt.text,
                        pause_ms = nxt.pause_ms,
                        speaker  = nxt.speaker,
                    )
                    i += 1
                    continue
                elif result and result[-1].lang == seg.lang:
                    # Клеим назад
                    prev = result[-1]
                    result[-1] = PodcastSegment(
                        lang     = prev.lang,
                        text     = prev.text + " " + seg.text,
                        pause_ms = seg.pause_ms,
                        speaker  = prev.speaker,
                    )
                    i += 1
                    continue

            result.append(seg)
            i += 1

        return result


# ─────────────────────────────────────────────
#  ПРЕВЬЮ В ТЕРМИНАЛЕ
# ─────────────────────────────────────────────

def print_preview(segments: list[PodcastSegment]) -> None:
    lang_colors = {
        "ru": "\033[94m",   # синий
        "en": "\033[92m",   # зелёный
        "de": "\033[93m",   # жёлтый
        "fr": "\033[95m",   # фиолетовый
        "es": "\033[91m",   # красный
    }
    RESET = "\033[0m"
    BOLD  = "\033[1m"

    total_chars = sum(len(s.text) for s in segments)
    lang_stats  = {}
    for s in segments:
        lang_stats[s.lang] = lang_stats.get(s.lang, 0) + 1

    print(f"\n{'─'*60}")
    print(f"{BOLD}📋 Превью скрипта подкаста{RESET}")
    print(f"{'─'*60}")
    print(f"   Сегментов:  {len(segments)}")
    print(f"   Символов:   {total_chars}")
    print(f"   Языки:      {', '.join(f'{l}({c})' for l,c in lang_stats.items())}")
    print(f"{'─'*60}\n")

    for i, seg in enumerate(segments):
        color = lang_colors.get(seg.lang, "\033[97m")
        flag  = {"ru":"🇷🇺","en":"🇬🇧","de":"🇩🇪","fr":"🇫🇷","es":"🇪🇸"}.get(seg.lang, "🌐")
        preview = seg.text[:100] + ("…" if len(seg.text) > 100 else "")
        print(f"  {color}[{i+1:02d}] {flag} {seg.lang} | ⏸ {seg.pause_ms}ms{RESET}")
        print(f"       {preview}\n")


# ─────────────────────────────────────────────
#  СОХРАНЕНИЕ JSON
# ─────────────────────────────────────────────

def save_json(segments: list[PodcastSegment], path: str) -> None:
    data = [s.to_dict() for s in segments]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n✅ JSON сохранён: {path}")
    print(f"   Сегментов: {len(data)}")


# ─────────────────────────────────────────────
#  ТОЧКА ВХОДА
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="📝 Умный конвертер текста → JSON для AI подкаста",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python text_to_podcast_json.py lecture.txt podcast.json
  python text_to_podcast_json.py lecture.txt podcast.json --preview
  python text_to_podcast_json.py --text "Привет. Hello!" out.json --preview
  python text_to_podcast_json.py lecture.txt out.json --min-chars 80 --max-chars 500
        """
    )
    parser.add_argument("input",         nargs="?",   help="Входной .txt файл")
    parser.add_argument("output",        nargs="?",   help="Выходной .json файл")
    parser.add_argument("--text",        type=str,    help="Текст напрямую (вместо файла)")
    parser.add_argument("--preview",     action="store_true", help="Показать превью в терминале")
    parser.add_argument("--no-merge",    action="store_true", help="Не объединять предложения одного языка")
    parser.add_argument("--min-chars",   type=int, default=40,  help="Мин. символов в сегменте (default: 40)")
    parser.add_argument("--max-chars",   type=int, default=400, help="Макс. символов в сегменте (default: 400)")
    parser.add_argument("--lang",        type=str, default="ru", help="Язык по умолчанию (default: ru)")
    args = parser.parse_args()

    # Получаем текст
    if args.text:
        raw_text = args.text
    elif args.input:
        try:
            with open(args.input, encoding="utf-8") as f:
                raw_text = f.read()
        except FileNotFoundError:
            print(f"❌ Файл не найден: {args.input}")
            sys.exit(1)
    else:
        print("❌ Укажи входной файл или --text '...'")
        parser.print_help()
        sys.exit(1)

    # Конвертируем
    splitter = SmartTextSplitter(
        default_lang    = args.lang,
        min_chars       = args.min_chars,
        max_chars       = args.max_chars,
        merge_same_lang = not args.no_merge,
    )

    print(f"\n🔍 Анализ текста ({len(raw_text)} символов)...")
    segments = splitter.convert(raw_text)

    if args.preview:
        print_preview(segments)

    # Сохраняем
    output_path = args.output or "podcast_script.json"
    save_json(segments, output_path)

    if not args.preview:
        lang_stats = {}
        for s in segments:
            lang_stats[s.lang] = lang_stats.get(s.lang, 0) + 1
        print(f"   Языки: {lang_stats}")
        print(f"\n   Запусти подкаст:")
        print(f"   python ai_podcast_tts.py --script {output_path} --speaker-wav my_voice.wav\n")


if __name__ == "__main__":
    main()