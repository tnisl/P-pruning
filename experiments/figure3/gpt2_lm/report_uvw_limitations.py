"""Render the GPT-2/UVW limitations tables from the three Kaggle results files."""

import argparse
import json
from pathlib import Path
from statistics import mean


def number(value, decimals=4):
    return f'{value:,.{decimals}f}'.translate(str.maketrans('.,', ',.'))


def table(headers, rows):
    def line(cells):
        return '| ' + ' | '.join(cells) + ' |'

    print(line(headers))
    print(line([':--'] + ['--:'] * (len(headers) - 1)))
    for row in rows:
        print(line(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('context', 'calibration', 'light'):
        parser.add_argument(name, type=Path, help='Path to this job’s results.json')
    args = parser.parse_args()
    context, calibration, light = (
        json.loads(path.read_text(encoding='utf-8')) for path in (args.context, args.calibration, args.light)
    )

    rows = []
    for length in (128, 512, 1024):
        run = context[str(length)]
        similarities = [number(mean(layer['median'] for layer in run[key]), 3)
                        for key in ('attention_similarity', 'ffn_similarity')]
        rows.append([f'{length:,}'.replace(',', '.'), number(100 * run['actual'], 3) + '%',
                     ' / '.join(similarities), number(run['validation_before_finetune']['perplexity'], 2),
                     number(run['after_finetune']['test']['perplexity'])])
    table(['Context calibration (token)', 'FLOPs giữ lại', 'Cosine attention / FFN',
           'Dev PPL trước fine-tune', 'Test PPL sau fine-tune'], rows)

    print()
    rows = []
    groups = ('người', 'đơn vị phân loại', 'còn lại')
    for label, run in (('Ngẫu nhiên', calibration['random_2024']),
                       ('Phân tầng gần đều', calibration['stratified_2024']),
                       ('Phân tầng nhẹ', light['stratified_light_2024'])):
        rows.append([label, '/'.join(str(run['anchor_groups'][group]) for group in groups),
                     number(100 * run['actual'], 3) + '%',
                     number(run['after_finetune']['validation']['perplexity']),
                     number(run['after_finetune']['test']['perplexity']),
                     *(number(run['test_groups'][group]['perplexity']) for group in groups)])
    table(['Lấy mẫu calibration', 'Số token theo nhóm', 'FLOPs giữ lại', 'Dev PPL',
           'Test PPL', 'Người', 'Đơn vị phân loại', 'Còn lại'], rows)


if __name__ == '__main__':
    main()
