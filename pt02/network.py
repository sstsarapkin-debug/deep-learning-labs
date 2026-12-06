"""Токены, декодер с post-LN и ручная генерация следующего токена."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from pt01.corpus import SEED, words_from_text
from pt01.language import WordBPE, END


class RussianCodec:
    def __init__(self, merges):
        self.bpe = WordBPE(merges)
        self.symbols = self.bpe.vocabulary()
        self.numbers = {piece: index for index, piece in enumerate(self.symbols)}

    def encode_words(self, words):
        return [self.numbers[piece] for word in words for piece in self.bpe.tokenize_word(word)]

    def encode(self, text):
        return self.encode_words(words_from_text(text))

    def decode(self, ids):
        return ''.join(self.symbols[index] for index in ids).replace(END, ' ').strip()


def restrict_nucleus(logits, probability):
    if not 0 < probability <= 1:
        raise ValueError('top_p должен быть в (0, 1]')
    sorted_logits, order = torch.sort(logits, descending=True)
    mass = torch.softmax(sorted_logits, dim=0).cumsum(dim=0)
    boundary = torch.searchsorted(mass, mass.new_tensor(probability)).item()
    count = min(boundary + 1, len(logits))
    # Включаем токен на границе p, даже если он сам пересекает порог.
    result = torch.full_like(logits, float('-inf'))
    result[order[:count]] = sorted_logits[:count]
    return result


class MultiHeadCausal(nn.Module):
    def __init__(self, width, heads, context, dropout):
        super().__init__()
        if width % heads:
            raise ValueError('ширина должна делиться на число голов')
        self.heads = heads
        self.head_size = width // heads
        self.qkv = nn.Linear(width, 3*width)
        self.mix = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        forbidden = torch.triu(torch.ones(context, context, dtype=torch.bool), diagonal=1)
        self.register_buffer('future', forbidden, persistent=False)

    def forward(self, states):
        batch, length, width = states.shape
        # (B,T,3*D) -> (3,B,H,T,D/H): три проекции в одной матрице.
        packed = self.qkv(states).reshape(batch, length, 3, self.heads, self.head_size)
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
        similarity = torch.matmul(query, key.transpose(-1, -2)) * self.head_size**-0.5
        similarity.masked_fill_(self.future[:length, :length], float('-inf'))
        attention = self.dropout(torch.softmax(similarity, dim=-1))
        attended = torch.matmul(attention, value)
        joined = attended.transpose(1, 2).reshape(batch, length, width)
        return self.dropout(self.mix(joined))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, hidden, context, dropout, pre_norm=False):
        super().__init__()
        self.pre_norm = pre_norm
        self.attention = MultiHeadCausal(width, heads, context, dropout)
        self.after_attention = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                                          nn.Dropout(dropout), nn.Linear(hidden, width), nn.Dropout(dropout))
        self.after_feed_forward = nn.LayerNorm(width)

    def forward(self, states):
        if self.pre_norm:
            attended = states + self.attention(self.after_attention(states))
            return attended + self.feed_forward(self.after_feed_forward(attended))
        attended = self.after_attention(states + self.attention(states))
        return self.after_feed_forward(attended + self.feed_forward(attended))


class AutoregressiveModel(nn.Module):
    def __init__(self, codec, width=96, layers=4, heads=3, hidden=384, context=128, dropout=0.1, pre_norm=False, tie_weights=True):
        super().__init__()
        self.codec = codec
        self.context = context
        self.embedding = nn.Embedding(len(codec.symbols), width)
        self.position = nn.Embedding(context, width)
        self.input_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([DecoderBlock(width, heads, hidden, context, dropout, pre_norm) for _ in range(layers)])
        self.output_norm = nn.LayerNorm(width) if pre_norm else nn.Identity()
        self.projection = nn.Linear(width, len(codec.symbols), bias=not tie_weights)
        self.apply(self.reset)
        # Один параметр участвует во входном представлении и в выходных логитах.
        if tie_weights:
            self.projection.weight = self.embedding.weight
        self.sampling_rng = None

    @staticmethod
    def reset(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids):
        length = ids.size(1)
        if not 0 < length <= self.context:
            raise ValueError('неверная длина окна')
        positions = torch.arange(length, device=ids.device)
        states = self.input_dropout(self.embedding(ids) + self.position(positions))
        for layer in self.layers:
            states = layer(states)
        return self.projection(self.output_norm(states))

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_p=None):
        if temperature < 0 or max_new_tokens < 0:
            raise ValueError('temperature и число новых токенов неотрицательны')
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError('top_p должен быть в (0, 1]')
        prompt_ids = self.codec.encode(prompt)
        if not prompt_ids:
            raise ValueError('затравка не содержит русских слов')
        device = self.embedding.weight.device
        if self.sampling_rng is None:
            self.sampling_rng = torch.Generator(device=device).manual_seed(SEED + 300)
        sequence = list(prompt_ids)
        mode = self.training
        self.eval()
        for _ in range(max_new_tokens):
            window = torch.tensor([sequence[-self.context:]], dtype=torch.long, device=device)
            logits = self(window)[0, -1]
            if temperature == 0:
                chosen = torch.argmax(logits).item()
            else:
                logits = logits / temperature
                if top_p is not None:
                    logits = restrict_nucleus(logits, top_p)
                chosen = torch.multinomial(torch.softmax(logits, dim=0), 1, generator=self.sampling_rng).item()
            sequence.append(chosen)
        self.train(mode)
        return {'text': self.codec.decode(sequence), 'ids': sequence[len(prompt_ids):]}


def repeated_fourgram(ids):
    previous = {}
    for position in range(len(ids)-3):
        four = tuple(ids[position:position+4])
        if four in previous:
            return position
        previous[four] = position
    return None


def take_windows(stream, starts, context):
    offsets = torch.as_tensor(starts, dtype=torch.long)[:, None] + torch.arange(context+1)
    joined = stream[offsets]
    return joined[:, :-1], joined[:, 1:]


def next_token_loss(model, inputs, targets, reduction='mean'):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction=reduction)


@torch.inference_mode()
def measure_windows(model, windows, device):
    inputs, targets = windows
    mode = model.training
    model.eval()
    total = 0.0
    for start in range(0, len(inputs), 5):
        x, y = inputs[start:start+5].to(device), targets[start:start+5].to(device)
        total += next_token_loss(model, x, y, reduction='sum').item()
    model.train(mode)
    return total / targets.numel()


@torch.inference_mode()
def score_token_stream(model, encoded, device, batch_size=16):
    if len(encoded) < 2:
        raise ValueError('нужны два токена или больше')
    model.eval()
    stream = torch.tensor(encoded, dtype=torch.long)
    first_length = min(model.context, len(encoded)-1)
    first_logits = model(stream[:first_length][None].to(device))[0]
    total = F.cross_entropy(first_logits, stream[1:first_length+1].to(device), reduction='sum').item()
    if len(encoded) > model.context+1:
        # Окно 0 заканчивается уже оцененной целью context; пропускаем его.
        remaining = stream.unfold(0, model.context+1, 1)[1:]
        for group in remaining.split(batch_size):
            last_logits = model(group[:, :-1].to(device))[:, -1]
            total += F.cross_entropy(last_logits, group[:, -1].to(device), reduction='sum').item()
    return total, len(encoded)-1
