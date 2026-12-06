"""Заочная работа 1: счетчики, вероятности, генерация и собственный BPE."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
import sys
import time

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
from pt01.corpus import SOURCE, SEED, load_corpus, holdout, save_json
from pt01.language import CountLanguageModel, WordBPE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast', action='store_true', help='200 слияний вместо 1500')
    options = parser.parse_args()
    started = time.perf_counter()
    destination = DIRECTORY / 'artifacts'
    destination.mkdir(exist_ok=True)
    corpus = load_corpus()
    training, validation = holdout(corpus)
    counts = Counter(corpus)
    model = CountLanguageModel().fit(training)
    original = validation[:12]
    mixed = list(original)
    random.Random(SEED).shuffle(mixed)
    samples = []
    for index, (temperature, first) in enumerate((t, word) for t in (0.5, 1.0, 2.0) for word in ('князь', 'она')):
        samples.append({'temperature': temperature, 'start': first,
                        'text': model.generate(first, temperature=temperature, seed=SEED+index)})
    evaluation = {
        'corpus': SOURCE, 'words': len(corpus), 'train_words': len(training),
        'val_words': len(validation), 'vocab_size': len(model.vocabulary), 'top20': counts.most_common(20),
        'perplexity': {str(alpha): math.exp(-model.logprob(validation, alpha)/(len(validation)-1))
                       for alpha in (1, 0.1, 0.01)},
        'likelihood': {'sentence': ' '.join(original), 'shuffled': ' '.join(mixed), 'alpha': model.alpha,
                       'logprob_sentence': model.logprob(original), 'logprob_shuffled': model.logprob(mixed),
                       'unseen_pairs_in_sentence': sum(model.pair_count(v,w)==0 for v,w in zip(original, original[1:]))},
        'generation': samples,
    }
    save_json(destination/'bigram.json', evaluation)
    tokenizer = WordBPE.train(counts, merge_count=200 if options.fast else 1500)
    letters = sum(len(word)*frequency for word, frequency in counts.items())
    token_total = sum(len(tokenizer.tokenize_word(word))*frequency for word, frequency in counts.items())
    save_json(destination/'bpe.json', {
        'num_merges': len(tokenizer.merges), 'vocab_size': len(tokenizer.vocabulary()),
        'merges': tokenizer.merges,
        'stats': {'chars': letters, 'words': len(corpus), 'tokens_bpe': token_total,
                  'tokens_per_word': token_total/len(corpus), 'compression_vs_chars': letters/token_total},
        'examples': {word: tokenizer.tokenize_word(word) for word in ('наполеон', 'сказала', 'неудовольствие')},
    })
    from pt01.report import make_report
    make_report()
    print(f'Слов: {len(corpus)}; перплексии: {evaluation["perplexity"]}', flush=True)
    print(f'Затрачено {time.perf_counter()-started:.2f} с', flush=True)


if __name__ == '__main__':
    main()
