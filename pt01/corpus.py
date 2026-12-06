"""Общий корпус и единая нормализация для двух работ."""
import json
from pathlib import Path
import re
from urllib.request import urlopen

SOURCE = 'https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt'
LOCAL_TEXT = Path(__file__).resolve().parent / 'corpus.txt'
RUSSIAN_WORD = re.compile(r'[а-я]+(?:-[а-я]+)*')
SEED = 17


def words_from_text(text):
    return RUSSIAN_WORD.findall(text.lower().replace('ё', 'е'))


def load_corpus():
    if not LOCAL_TEXT.is_file():
        with urlopen(SOURCE, timeout=90) as response:
            contents = response.read()
        contents.decode('utf-8-sig')
        staging = LOCAL_TEXT.with_suffix('.download')
        staging.write_bytes(contents)
        staging.replace(LOCAL_TEXT)
    return words_from_text(LOCAL_TEXT.read_text(encoding='utf-8-sig'))


def holdout(words):
    boundary = len(words) * 9 // 10
    return words[:boundary], words[boundary:]


def save_json(destination, value):
    Path(destination).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                           allow_nan=False) + '\n', encoding='utf-8')
