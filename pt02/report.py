"""Отчет об обучении и генерации из сохраненных артефактов."""
import csv
import json
from pathlib import Path


def make_report():
    folder=Path(__file__).resolve().parent
    def read(name):
        return json.loads((folder/'artifacts'/name).read_text(encoding='utf-8'))
    config=read('tiny_config.json')
    progress=read('samples.json')
    generation=read('generation.json')
    evaluation=read('eval.json')
    with (folder/'artifacts/train_curve.csv').open(encoding='utf-8') as file:
        all_rows=list(csv.DictReader(file))
    show={0,50,100,config['steps']} if config['steps']==200 else {0,100,500,1000,1500,config['steps']}
    curve='\n'.join(f"| {r['step']} | {float(r['train_loss']):.4f} | {float(r['val_loss']):.4f} |" for r in all_rows if int(r['step']) in show)
    samples='\n\n'.join(f"**После шага {sample['step']}:** {sample['text']}" for sample in progress['samples'])
    settings='\n'.join(f"| {r['name']} | {r['temperature']} | {r['top_p'] if r['top_p'] else '—'} | {r['n_tokens']} | {r.get('loop_start') if r.get('loop_start') is not None else '—'} |" for r in generation['runs'])
    texts='\n\n'.join(f"**{r['name']}:** {r['text']}" for r in generation['runs'])
    scores='\n'.join(f"| {name} | {evaluation[name]['tokens']} | {evaluation[name]['nats_per_word']:.4f} | {evaluation[name]['ppl_per_word']:.2f} |" for name in ['bigram','tiny'])
    winner='счетчиковая модель' if evaluation['bigram']['nats_per_word']<evaluation['tiny']['nats_per_word'] else 'трансформер'
    mode='Полный прогон.' if config['steps']==2000 else 'Быстрый прогон: перед сдачей повторить без --fast.'
    schedule = ('постоянная скорость после разогрева' if config['lr_schedule']=='linear_warmup_constant' else 'косинусное снижение до 20% максимума')
    norm = 'pre-LN с финальной нормализацией' if config.get('normalization')=='pre_ln' else 'post-LN'
    sharing = 'Входной эмбеддинг и выходная проекция используют общий параметр.' if config['weight_tying'] else 'Выходная проекция независима от входного эмбеддинга.'
    text=f'''# Обучение небольшого декодера

## Что сделано

Свой attention через одну матрицу QKV, причинную маску и {config['n_heads']} головы; {config['n_layers']} блока {norm}. Ширина {config['d_model']}, скрытый слой {config['d_ff']}, контекст {config['context']}, dropout {config['dropout']}. {sharing} BPE из pt01: {config['bpe_merges']} слияний, {config['vocab_size']} токена. AdamW, максимум lr {config['lr']}, разогрев {config['warmup']} шагов, {schedule}; batch {config['batch']}, seed {config['seed']}. {mode} Запуск: `python pt02/run.py`.

## Что получилось

Параметров: **{config['n_params']}**. Цикл обучения с промежуточными проверками и образцами: **{config['train_minutes']:.2f} мин** на {config['device']}. Train: {config['train_tokens']} токенов, validation: {config['val_tokens']}. Проверочные окна — 20 фиксированных равномерно расположенных фрагментов.

| Шаг | Средний train loss за интервал | Validation loss |
| --- | ---: | ---: |
{curve}

<details>
<summary>Образцы одной затравки при T=0.8 и 60 новых токенах</summary>

{samples}

</details>

| Режим | T | top-p | Новых токенов | Начало повторной четверки |
| --- | ---: | ---: | ---: | ---: |
{settings}

<details>
<summary>Тексты четырех режимов</summary>

{texts}

</details>

При низкой температуре модель чаще выбирает лидеров распределения, при высокой чаще ошибается в частях слов. Top-p оставляет минимальный набор с общей массой не меньше заданного порога, включая пересекающий его токен. Жадный выбор может воспроизводить один и тот же вероятный оборот. Повтор четверки — индикатор из задания, который сам по себе не доказывает бесконечный цикл.

На первых {evaluation['words']} отложенных словах:

| Модель | Оцененных целей | Нат на слово | PPL на слово |
| --- | ---: | ---: | ---: |
{scores}

На этом фрагменте победила модель: **{winner}**. Сравнение ведется по сумме отрицательных log P, деленной на одно и то же число исходных слов. Первое слово у биграммы и первый токен у декодера не оцениваются. Токенные цели не пересчитываются повторно, контекст сдвигается до 128 предыдущих токенов. У счетчиков точная память частых пар; у декодера параметры обобщаются между контекстами, поэтому победитель зависит от обучения, а не только от числа параметров.

## Что не получилось и почему

Небольшой декодер допускает выдуманные словоформы и повторения; длинная связность не достигнута. Dropout регуляризует обучение, но его отдельный эффект без контрольного опыта не измерен. BPE использует весь корпус по условию pt01, языковые модели обучаются только на train. Проверочные окна и первые {evaluation['words']} слов не описывают качество на любом русском тексте. Бонусы и сохранение весов не выполнялись.
'''
    (folder/'README.md').write_text(text,encoding='utf-8')


if __name__ == '__main__':
    make_report()
