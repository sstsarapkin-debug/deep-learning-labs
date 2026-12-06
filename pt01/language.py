"""Счетчиковая модель и классический BPE с полным пересчетом пар."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import numpy as np

ALPHABET = 'абвгдежзийклмнопрстуфхцчшщъыьэюя-'
END = '</w>'


class CountLanguageModel:
    def __init__(self, alpha=0.01):
        if alpha <= 0:
            raise ValueError('alpha > 0')
        self.alpha = alpha

    def fit(self, words):
        if len(words) < 2:
            raise ValueError('нужны хотя бы два обучающих слова')
        self.word_counts = Counter(words)
        self.vocabulary = tuple(sorted(self.word_counts)) + ('<unk>',)
        self.known_words = set(self.word_counts)
        self.next_words = defaultdict(Counter)
        for previous, following in zip(words, words[1:]):
            self.next_words[previous][following] += 1
        self.context_totals = {word: sum(row.values()) for word, row in self.next_words.items()}
        return self

    def _known(self, word):
        return word if word in self.known_words else '<unk>'

    def pair_count(self, previous, following):
        row = self.next_words.get(self._known(previous), {})
        return row.get(self._known(following), 0)

    def prob(self, previous, following, alpha=None):
        smoothing = self.alpha if alpha is None else alpha
        previous = self._known(previous)
        denominator = self.context_totals.get(previous, 0) + smoothing * len(self.vocabulary)
        return (self.pair_count(previous, following) + smoothing) / denominator

    def logprob(self, words, alpha=None):
        return sum(math.log(self.prob(words[i-1], words[i], alpha)) for i in range(1, len(words)))

    def generate(self, start, length=30, temperature=1.0, seed=17):
        if length < 1 or temperature <= 0:
            raise ValueError('length >= 1, temperature > 0')
        random = np.random.default_rng(seed)
        generated = [start]
        for _ in range(length - 1):
            counts = self.next_words.get(self._known(generated[-1]), {})
            values = np.fromiter((counts.get(word, 0) for word in self.vocabulary), dtype=np.float64)
            # В логарифмах можно безопасно менять даже очень низкую температуру.
            log_weights = np.log(values + self.alpha) / temperature
            weights = np.exp(log_weights - log_weights.max())
            distribution = weights / weights.sum()
            generated.append(self.vocabulary[random.choice(len(self.vocabulary), p=distribution)])
        return ' '.join(generated)


def replace_occurrences(sequence, selected):
    """Сливаем все неперекрывающиеся вхождения пары слева направо."""
    result = []
    cursor = 0
    while cursor < len(sequence):
        if cursor + 1 < len(sequence) and (sequence[cursor], sequence[cursor+1]) == selected:
            result.append(''.join(selected))
            cursor += 2
        else:
            result.append(sequence[cursor])
            cursor += 1
    return tuple(result)


class WordBPE:
    def __init__(self, merges=()):
        self.merges = [tuple(pair) for pair in merges]
        self.rank = {}
        for position, pair in enumerate(self.merges):
            self.rank.setdefault(pair, position)

    @classmethod
    def train(cls, frequencies, merge_count, minimum_frequency=3):
        # Порядок типов — первое появление слова в корпусе. Он разрешает ничьи.
        entries = [(tuple(word) + (END,), frequency) for word, frequency in frequencies.items()
                   if frequency >= minimum_frequency]
        learned = []
        for iteration in range(merge_count):
            pair_frequency = Counter()
            for symbols, frequency in entries:
                for pair in zip(symbols, symbols[1:]):
                    pair_frequency[pair] += frequency
            if not pair_frequency:
                raise ValueError('словарь исчерпан до нужного числа слияний')
            selected = pair_frequency.most_common(1)[0][0]
            learned.append(selected)
            entries = [(replace_occurrences(symbols, selected), frequency)
                       for symbols, frequency in entries]
            if (iteration + 1) % 100 == 0:
                print(f'BPE: выполнено {iteration+1} из {merge_count} слияний', flush=True)
        return cls(learned)

    @lru_cache(maxsize=100_000)
    def tokenize_word(self, word):
        pieces = list(word) + [END]
        while len(pieces) > 1:
            # Среди существующих пар ищем самый ранний ранг; при ничьей — слева.
            choices = [(self.rank[pair], offset) for offset, pair in enumerate(zip(pieces, pieces[1:]))
                       if pair in self.rank]
            if not choices:
                return tuple(pieces)
            offset = min(choices)[1]
            pieces = pieces[:offset] + [pieces[offset] + pieces[offset+1]] + pieces[offset+2:]
        return tuple(pieces)

    def vocabulary(self):
        # Базовые символы идут первыми, новые токены — в порядке обучения.
        symbols = list(ALPHABET) + [END]
        available = set(symbols)
        for first, second in self.merges:
            for token in (first, second, first + second):
                if token not in available:
                    symbols.append(token)
                    available.add(token)
        return symbols
