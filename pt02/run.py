"""Заочная работа 2: post-LN Transformer с общими весами эмбеддингов."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
from pt01.corpus import SEED, load_corpus, holdout, save_json
from pt01.language import CountLanguageModel
from pt02.network import (RussianCodec, AutoregressiveModel, repeated_fourgram,
                          take_windows, next_token_loss, measure_windows, score_token_stream)

PROMPT = 'князь андрей'


def learning_rate(step, total, maximum, warmup):
    if step <= warmup:
        return maximum * step / warmup
    progress = (step - warmup) / (total - warmup)
    return maximum * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)


def evaluation_row(nats, token_count, word_count):
    per_word = nats / word_count
    return {'tokens': token_count, 'nats_total': nats,
            'nats_per_word': per_word, 'ppl_per_word': math.exp(per_word)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--bpe', type=Path, default=DIRECTORY.parent/'pt01/artifacts/bpe.json')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=min(os.cpu_count() or 1, 2))
    options = parser.parse_args()
    if not options.bpe.is_absolute():
        options.bpe = DIRECTORY/options.bpe
    if not options.bpe.is_file():
        parser.error('сначала выполните python pt01/run.py: нужен bpe.json')
    if options.threads < 1:
        parser.error('число потоков должно быть положительным')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(options.threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    learned_bpe = json.loads(options.bpe.read_text(encoding='utf-8'))
    codec = RussianCodec(learned_bpe['merges'])
    words = load_corpus()
    train_words, val_words = holdout(words)
    train_stream = torch.tensor(codec.encode_words(train_words), dtype=torch.long)
    val_stream = torch.tensor(codec.encode_words(val_words), dtype=torch.long)
    cfg = {'vocab_size': len(codec.symbols), 'd_model': 64 if options.fast else 96,
           'n_layers': 2 if options.fast else 4, 'n_heads': 2 if options.fast else 3,
           'd_ff': 256 if options.fast else 384, 'context': 128, 'n_params': 0,
           'steps': 200 if options.fast else 2000,
           'batch': 16 if options.fast else 32, 'lr': 1.2e-3, 'seed': SEED,
           'train_tokens': len(train_stream), 'val_tokens': len(val_stream),
           'bpe_merges': len(codec.bpe.merges), 'device': options.device,
           'dropout': 0.1, 'weight_tying': not options.fast, 'warmup': 10 if options.fast else 100,
           'lr_schedule': 'linear_warmup_constant' if options.fast else 'linear_warmup_cosine_to_20_percent',
           'threads': options.threads, 'normalization': 'pre_ln' if options.fast else 'post_ln'}
    device = torch.device(options.device)
    model = AutoregressiveModel(codec, width=cfg['d_model'], layers=cfg['n_layers'], heads=cfg['n_heads'],
                                hidden=cfg['d_ff'], context=cfg['context'], dropout=cfg['dropout'],
                                pre_norm=options.fast, tie_weights=cfg['weight_tying']).to(device)
    cfg['n_params'] = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0.05)
    starts_rng = random.Random(SEED + 100)
    validation_windows = take_windows(val_stream, torch.linspace(0, len(val_stream)-cfg['context']-1, 20).long(), cfg['context'])
    initial_windows = take_windows(train_stream, torch.linspace(0, len(train_stream)-cfg['context']-1, 20).long(), cfg['context'])
    history = [{'step': 0, 'train_loss': measure_windows(model, initial_windows, device),
                'val_loss': measure_windows(model, validation_windows, device)}]
    examples = [{'step': 0, 'text': model.generate(PROMPT, 60, temperature=0.8)['text']}]
    print(f"Шаг 0: train={history[0]['train_loss']:.4f}, val={history[0]['val_loss']:.4f}; параметров {cfg['n_params']}", flush=True)
    watch_steps = {50, 100, cfg['steps']} if options.fast else {100, 500, cfg['steps']}
    interval = 25 if options.fast else 100
    running = 0.0
    began = time.perf_counter()
    model.train()
    for step in range(1, cfg['steps']+1):
        starts = [starts_rng.randrange(len(train_stream)-cfg['context']) for _ in range(cfg['batch'])]
        x, y = take_windows(train_stream, starts, cfg['context'])
        current_lr = learning_rate(step, cfg['steps'], cfg['lr'], cfg['warmup'])
        if options.fast:
            current_lr = cfg['lr'] * min(1.0, step / cfg['warmup'])
        for group in optimizer.param_groups:
            group['lr'] = current_lr
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(model, x.to(device), y.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running += loss.item()
        if step % interval == 0:
            row = {'step': step, 'train_loss': running/interval,
                   'val_loss': measure_windows(model, validation_windows, device)}
            history.append(row)
            running = 0.0
            print(f"Шаг {step}/{cfg['steps']}: train={row['train_loss']:.4f}, val={row['val_loss']:.4f}, время={(time.perf_counter()-began)/60:.2f} мин", flush=True)
        if step in watch_steps:
            examples.append({'step': step, 'text': model.generate(PROMPT, 60, temperature=0.8)['text']})
    cfg['train_minutes'] = (time.perf_counter()-began)/60
    out = DIRECTORY/'artifacts'
    out.mkdir(exist_ok=True)
    save_json(out/'tiny_config.json', cfg)
    with (out/'train_curve.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['step', 'train_loss', 'val_loss'])
        writer.writeheader()
        writer.writerows(history)
    save_json(out/'samples.json', {'prompt': PROMPT, 'temperature': 0.8, 'samples': examples})
    new_tokens = 40 if options.fast else 80
    outputs = []
    for name, temperature, nucleus in [('greedy', 0.0, None), ('t0.7', 0.7, None),
                                        ('t1.5', 1.5, None), ('top_p0.9', 1.0, 0.9)]:
        sample = model.generate(PROMPT, new_tokens, temperature, nucleus)
        row = {'name': name, 'temperature': temperature, 'top_p': nucleus,
               'text': sample['text'], 'ids': sample['ids'], 'n_tokens': len(sample['ids'])}
        if name == 'greedy':
            row['loop_start'] = repeated_fourgram(sample['ids'])
        outputs.append(row)
    save_json(out/'generation.json', {'model': 'tiny', 'prompt': PROMPT, 'max_new_tokens': new_tokens, 'runs': outputs})
    selected_words = val_words[:300 if options.fast else 2000]
    count_model = CountLanguageModel(alpha=0.01).fit(train_words)
    bigram = evaluation_row(-count_model.logprob(selected_words), len(selected_words)-1, len(selected_words))
    bigram['alpha'] = 0.01
    nats, token_count = score_token_stream(model, codec.encode_words(selected_words), device)
    tiny = evaluation_row(nats, token_count, len(selected_words))
    save_json(out/'eval.json', {'words': len(selected_words), 'bigram': bigram, 'tiny': tiny})
    from pt02.report import make_report
    make_report()
    print(f"Нат на слово: счетчики {bigram['nats_per_word']:.4f}; трансформер {tiny['nats_per_word']:.4f}", flush=True)


if __name__ == '__main__':
    main()
