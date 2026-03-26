import argparse
import json
from pathlib import Path

import polars as pl


DEFAULT_COLUMNS = [
    'order_book_id',
    'timestamps',
    'open',
    'high',
    'low',
    'close',
    'volume',
    'amount',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare Kronos dataset file from CS_sp multifreq parquet files.')
    parser.add_argument('--dataset-root', required=True, help='Root of multifreq dataset pack.')
    parser.add_argument('--freq', required=True, choices=['1d', '15m', '1m'], help='Frequency subdirectory.')
    parser.add_argument('--split', default='train', choices=['train', 'test'], help='Dataset split to read.')
    parser.add_argument('--start-date', required=True, help='Inclusive start date, YYYY-MM-DD.')
    parser.add_argument('--end-date', required=True, help='Inclusive end date, YYYY-MM-DD.')
    parser.add_argument('--output-csv', required=True, help='Output dataset path. Supports .csv or .parquet.')
    parser.add_argument('--output-manifest', default='', help='Optional manifest JSON path.')
    parser.add_argument('--also-parquet', action='store_true', help='When writing CSV, also materialize a sibling parquet sidecar.')
    parser.add_argument('--symbol-list', default='', help='Path to text file with one symbol per line. Only include these symbols.')
    return parser.parse_args()


def select_files(dataset_dir: Path, start_date: str, end_date: str):
    parquet_files = sorted(dataset_dir.glob('*.parquet'))
    if not parquet_files:
        raise FileNotFoundError(f'no parquet files found in {dataset_dir}')
    return [p for p in parquet_files if start_date <= p.stem <= end_date]


def build_lazyframe(files):
    if not files:
        raise ValueError('no files selected for output')
    lazy = pl.scan_parquet([str(p) for p in files])
    schema_names = lazy.collect_schema().names()
    rename_map = {}
    if 'datetime' in schema_names:
        rename_map['datetime'] = 'timestamps'
    elif 'date' in schema_names:
        rename_map['date'] = 'timestamps'
    if 'total_turnover' in schema_names and 'amount' not in schema_names:
        rename_map['total_turnover'] = 'amount'
    if rename_map:
        lazy = lazy.rename(rename_map)
    missing = [c for c in DEFAULT_COLUMNS if c not in lazy.collect_schema().names()]
    if missing:
        raise ValueError(f'missing required columns: {missing}')
    return lazy.select(DEFAULT_COLUMNS)


def write_csv(files, output_path: Path, symbol_set=None):
    if output_path.exists():
        output_path.unlink()
    with output_path.open('w', encoding='utf-8', newline='') as csv_f:
        wrote_header = False
        for idx, parquet_path in enumerate(files, start=1):
            df = pl.read_parquet(parquet_path)
            if 'datetime' in df.columns:
                df = df.rename({'datetime': 'timestamps'})
            elif 'date' in df.columns:
                df = df.rename({'date': 'timestamps'})
            if 'total_turnover' in df.columns and 'amount' not in df.columns:
                df = df.rename({'total_turnover': 'amount'})
            df = df.select(DEFAULT_COLUMNS)
            if symbol_set:
                df = df.filter(pl.col('order_book_id').is_in(symbol_set))
            if df.is_empty():
                continue
            df.write_csv(csv_f, include_header=not wrote_header)
            wrote_header = True
            if idx % 100 == 0:
                print(f'processed {idx} files into CSV')


def write_parquet(files, output_path: Path, symbol_set=None):
    if output_path.exists():
        output_path.unlink()
    lazy = build_lazyframe(files)
    if symbol_set:
        lazy = lazy.filter(pl.col('order_book_id').is_in(symbol_set))
    lazy.sink_parquet(str(output_path))


def build_manifest(lazy: pl.LazyFrame, args, output_path: Path, files):
    summary = lazy.select(
        pl.len().alias('rows'),
        pl.col('order_book_id').n_unique().alias('symbols'),
        pl.col('timestamps').min().alias('min_timestamp'),
        pl.col('timestamps').max().alias('max_timestamp'),
    ).collect().to_dicts()[0]
    return {
        'dataset_root': str(Path(args.dataset_root)),
        'freq': args.freq,
        'split': args.split,
        'start_date': args.start_date,
        'end_date': args.end_date,
        'output_path': str(output_path),
        'files_processed': len(files),
        'rows': int(summary['rows']),
        'symbols': int(summary['symbols']),
        'min_timestamp': None if summary['min_timestamp'] is None else str(summary['min_timestamp']),
        'max_timestamp': None if summary['max_timestamp'] is None else str(summary['max_timestamp']),
    }


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_root) / args.freq / args.split
    selected_files = select_files(dataset_dir, args.start_date, args.end_date)
    if not selected_files:
        raise FileNotFoundError(f'no parquet files selected in {dataset_dir} for range {args.start_date}..{args.end_date}')

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    symbol_set = None
    if args.symbol_list:
        sym_path = Path(args.symbol_list)
        symbols = [line.strip() for line in sym_path.read_text().splitlines() if line.strip()]
        symbol_set = set(symbols)
        print(f'Filtering to {len(symbol_set)} symbols from {sym_path}')

    if output_path.suffix.lower() == '.parquet':
        write_parquet(selected_files, output_path, symbol_set)
    elif output_path.suffix.lower() == '.csv':
        write_csv(selected_files, output_path, symbol_set)
        if args.also_parquet:
            sidecar = output_path.with_suffix('.parquet')
            print(f'writing parquet sidecar: {sidecar}')
            write_parquet(selected_files, sidecar, symbol_set)
    else:
        raise ValueError(f'unsupported output path: {output_path}')

    manifest_lazy = build_lazyframe(selected_files)
    if symbol_set:
        manifest_lazy = manifest_lazy.filter(pl.col('order_book_id').is_in(symbol_set))
    manifest = build_manifest(manifest_lazy, args, output_path, selected_files)
    if args.also_parquet and output_path.suffix.lower() == '.csv':
        manifest['parquet_sidecar'] = str(output_path.with_suffix('.parquet'))

    manifest_path = Path(args.output_manifest) if args.output_manifest else output_path.with_suffix('.manifest.json')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
