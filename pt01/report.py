"""Короткий отчет строится из фактически рассчитанных JSON."""
import json
from pathlib import Path


def make_report():
    folder = Path(__file__).resolve().parent
    data = json.loads((folder/'artifacts/bigram.json').read_text(encoding='utf-8'))
    bpe = json.loads((folder/'artifacts/bpe.json').read_text(encoding='utf-8'))
    likelihood = data['likelihood']
    table = '\n'.join(f'| {alpha} | {score:.2f} |' for alpha,score in data['perplexity'].items())
    top = ', '.join(f'{word}: {count}' for word,count in data['top20'])
    selected = [item for item in data['generation'] if (item['temperature'],item['start']) in [(0.5,'она'),(2.0,'князь')]]
    examples = '\n\n'.join(f"**T={item['temperature']}, старт «{item['start']}»:** {item['text']}" for item in selected)
    pieces = '\n'.join(f"- `{word}` → `{' | '.join(tokens)}`" for word,tokens in bpe['examples'].items())
    mode = 'полный прогон' if bpe['num_merges'] >= 1500 else 'быстрый прогон; перед сдачей нужен полный'
    text = f'''# Счетчиковая модель и BPE

## Что сделано

Нормализован корпус «Война и мир», построены счетчики переходов, реализованы `fit`, `prob`, `logprob`, `generate`. Использованы стандартная библиотека и NumPy. BPE обучен на частотах всего корпуса; на каждом шаге пары пересчитываются полностью, порог частоты слова — 3, ничьи разрешаются порядком появления в корпусе. Счетчиковая модель видит только первые 90% слов. Seed 17; {mode}. Запуск: `python pt01/run.py`.

## Что получилось

Всего {data['words']} слов: train {data['train_words']}, validation {data['val_words']}. Словарь модели — {data['vocab_size']} с `<unk>`. Частые слова всего корпуса: {top}.

| Сглаживание alpha | Перплексия |
| --- | ---: |
{table}

Из трех значений лучше alpha=0.01: оно защищает от нулей, но меньше оттягивает вероятность от наблюдавшихся переходов. При alpha=1 слишком большая общая добавка alpha·V ухудшает предсказания.

Исходный фрагмент: «{likelihood['sentence']}». Перемешанный: «{likelihood['shuffled']}». Log P: {likelihood['logprob_sentence']:.3f} и {likelihood['logprob_shuffled']:.3f}; невиданных исходных пар — {likelihood['unseen_pairs_in_sentence']}. Без сглаживания хотя бы один log 0 делает всю сумму бесконечно отрицательной.

{examples}

BPE: {bpe['num_merges']} слияний, {bpe['vocab_size']} элементов словаря; {bpe['stats']['tokens_per_word']:.3f} токена на слово, букв в {bpe['stats']['compression_vs_chars']:.3f} раза больше, чем BPE-токенов.

{pieces}

## Что не получилось и почему

Из правдоподобия соседних слов не получается понимание целой фразы: контекст биграммы равен одному слову. При высокой температуре хвост большого словаря дает много случайных редких слов. Полный пересчет BPE легко проверить вручную, но он медленнее обновления только затронутых пар. Неизвестные слова отображаются в `<unk>`; последнее слово train не добавляет исходящего перехода, чтобы вероятности строк нормировались точно. Бонусы не выполнялись.
'''
    (folder/'README.md').write_text(text,encoding='utf-8')


if __name__ == '__main__':
    make_report()
