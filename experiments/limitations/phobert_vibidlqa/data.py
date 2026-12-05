"""Prepare paired calibration inputs and extractive Vietnamese QA features."""
import csv
from functools import lru_cache
from pathlib import Path
import random
import re
import unicodedata

from pyvi import ViTokenizer


LENGTHS = (128, 256)
COUNTS = (200, 400)
STRIDE = 96
MAX_QUESTION = 64
SPECIAL = 4  # <s> question </s></s> context </s>


def compact(text):
    return re.sub(r'[\s_]+', '', text)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        return [{key: unicodedata.normalize('NFC', row[key].strip())
                 for key in ('context', 'question', 'extractive_answer')}
                for row in csv.DictReader(source)]


def split_training(rows, seed):
    # Keep identical provisions on the same side of the train/dev split.
    groups = sorted({compact(row['context']) for row in rows})
    random.Random(seed).shuffle(groups)
    dev_keys = set(groups[:max(1, round(0.1 * len(groups)))])
    return [[row for row in rows if (compact(row['context']) in dev_keys) == dev]
            for dev in (False, True)]


@lru_cache(maxsize=None)
def segment(text):
    return unicodedata.normalize('NFC', ' '.join(ViTokenizer.tokenize(text).split()))


def encode_context(text, tokenizer):
    # The checkpoint's PhoBERT tokenizer applies BPE to each whitespace-delimited word.
    # Track the source span as the BPE pieces advance through that word.
    tokens, offsets = [], []
    for word in re.finditer(r'\S+', text):
        start = word.start()
        pieces = tokenizer.bpe(word.group()).split(' ')
        for index, piece in enumerate(pieces):
            surface = piece.removesuffix('@@') if index < len(pieces) - 1 else piece
            stop = start + len(surface)
            if text[start:stop] != surface:
                raise ValueError(f'PhoBERT BPE offset mismatch for {word.group()!r}')
            tokens.append(piece)
            offsets.append((start, stop))
            start = stop
        if start != word.end():
            raise ValueError(f'Incomplete PhoBERT BPE offsets for {word.group()!r}')
    return tokenizer.convert_tokens_to_ids(tokens), offsets


def encode_rows(rows, tokenizer):
    @lru_cache(maxsize=None)
    def context_features(text):
        segmented = segment(text)
        ids, offsets = encode_context(segmented, tokenizer)
        char_positions = [i for i, char in enumerate(segmented) if not char.isspace() and char != '_']
        return segmented, ids, offsets, char_positions, compact(segmented).lower()

    result = []
    for row in rows:
        segmented, ids, offsets, chars, haystack = context_features(row['context'])
        answer = row['extractive_answer']
        # Labels are aligned in the same segmented string used by the tokenizer.
        answer_match = compact(unicodedata.normalize('NFC', segment(answer))).lower()
        spans = []
        if answer_match:
            for match in re.finditer(r'(?=' + re.escape(answer_match) + r')', haystack):
                start, stop = chars[match.start()], chars[match.start() + len(answer_match) - 1] + 1
                if ((start and segmented[start - 1].isalnum() and segmented[start].isalnum()) or
                        (stop < len(segmented) and segmented[stop - 1].isalnum() and segmented[stop].isalnum())):
                    continue
                overlaps = [i for i, (left, right) in enumerate(offsets) if right > start and left < stop]
                if overlaps:
                    spans.append((overlaps[0], overlaps[-1]))
        question_tokens = encode_context(segment(row['question']), tokenizer)[0][:MAX_QUESTION]
        result.append({'question': question_tokens, 'context': ids, 'offsets': offsets, 'text': segmented,
                       'answer': answer, 'spans': spans})
    return result


def input_ids(row, start, stop):
    return [0, *row['question'], 2, 2, *row['context'][start:stop], 2]


def capacity(row, length):
    return length - len(row['question']) - SPECIAL


def make_features(rows, train=False):
    features, references, covered = [], [], 0
    for row_id, row in enumerate(rows):
        room = capacity(row, max(LENGTHS))
        has_answer = False
        for start in range(0, max(1, len(row['context'])), STRIDE):
            stop = min(start + room, len(row['context']))
            span = next(((a, b) for a, b in row['spans'] if start <= a <= b < stop), None)
            has_answer |= span is not None
            if not train or span is not None:
                ids = input_ids(row, start, stop)
                feature = {'input_ids': ids + [1] * (256 - len(ids)),
                           'attention_mask': [1] * len(ids) + [0] * (256 - len(ids))}
                first = len(row['question']) + 3
                feature.update(start_positions=first + span[0] - start if span else 0,
                               end_positions=first + span[1] - start if span else 0)
                features.append(feature)
                references.append((row_id, first, start, stop))
            if stop == len(row['context']) or (train and span is not None):
                break
        covered += has_answer
    return features, references, covered


def calibration_pairs(rows, seed):
    candidates = []
    for row_id, row in enumerate(rows):
        room = capacity(row, max(LENGTHS))
        # Only positions that admit a full, symmetric 256-token input.
        candidates.extend((row_id, start + room // 2) for start in range(len(row['context']) - room + 1))
    anchors = random.Random(seed).sample(candidates, max(COUNTS))
    paired = {}
    for length in LENGTHS:
        paired[length] = []
        for row_id, anchor in anchors:
            row = rows[row_id]
            room = capacity(row, length)
            full_start = anchor - capacity(row, max(LENGTHS)) // 2
            start = anchor - room // 2
            first = len(row['question']) + 3
            # RoBERTa non-padding positions start at 2.
            positions = [*range(2, first + 2),
                         *range(first + start - full_start + 2, first + start - full_start + room + 2),
                         257]
            paired[length].append((input_ids(row, start, start + room), positions, first + anchor - start))
    return paired, anchors
