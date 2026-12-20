"""Rank bounded source excerpts using terms from the current issue."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import stat
import time

SOURCE_EXTENSIONS = {'.py', '.pyi', '.sh', '.js', '.jsx', '.ts', '.tsx', '.go', '.rs',
                     '.c', '.h', '.cpp', '.java', '.rb', '.yaml', '.yml', '.toml'}
SKIP_DIRECTORIES = {'.git', '.hg', '.svn', '.venv', 'venv', '.tox', 'node_modules',
                    '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
                    'build', 'dist', 'vendor'}
STOP_WORDS = frozenset(('a an and are as at be by can does for from has have in is it '
                        'of on or should that the their then to was were when where '
                        'which will with would you fix bug issue change instead').split())
WORD = re.compile(r'[^\W_][\w]*', re.UNICODE)
SUBWORD = re.compile(r'_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
MAX_ENTRIES = 20000
MAX_FILES = 2000
MAX_FILE_BYTES = 512 * 1024
MAX_BYTES = 12 * 1024**2
MAX_SECONDS = 5
WINDOW = 24
MAX_EXCERPTS = 3
MAX_OUTPUT_BYTES = 4200


def terms(text):
    for match in WORD.finditer(text):
        word = match.group().casefold()
        if 2 <= len(word) <= 80 and word not in STOP_WORDS:
            yield word
            for part in SUBWORD.split(match.group()):
                part = part.casefold()
                if part != word and len(part) >= 2 and part not in STOP_WORDS:
                    yield part


def source_files(root, deadline, stats):
    pending = [root]
    while pending:
        children = []
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if stats['entries_visited'] >= MAX_ENTRIES or time.monotonic() >= deadline:
                        stats['search_truncated'] = True
                        return
                    stats['entries_visited'] += 1
                    children.append(entry)
        except OSError:
            stats['files_skipped'] += 1
            continue
        for entry in sorted(children, key=lambda item: item.name, reverse=True):
            if (entry.name.startswith('.adk_exec_') or entry.is_symlink()
                    or (os.name == 'nt' and os.path.isjunction(entry.path))):
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name not in SKIP_DIRECTORIES:
                    pending.append(Path(entry.path))
            elif Path(entry.name).suffix.casefold() in SOURCE_EXTENSIONS:
                yield Path(entry.path)


def read_source(path, stats):
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_FILE_BYTES:
            stats['files_skipped'] += 1
            return None
        with path.open('rb') as stream:
            raw = stream.read(min(MAX_FILE_BYTES, MAX_BYTES - stats['bytes_scanned']) + 1)
    except OSError:
        stats['files_skipped'] += 1
        return None
    stats['bytes_scanned'] += len(raw)
    if len(raw) > MAX_FILE_BYTES or stats['bytes_scanned'] > MAX_BYTES or b'\0' in raw:
        stats['files_skipped'] += 1
        return None
    return raw.decode('utf-8', errors='replace')


def rank_files(root, query, stats):
    deadline = time.monotonic() + MAX_SECONDS
    matches, frequencies = [], Counter()
    total_length = 0
    for path in source_files(root, deadline, stats):
        if (stats['files_scanned'] >= MAX_FILES or stats['bytes_scanned'] >= MAX_BYTES
                or time.monotonic() >= deadline):
            stats['search_truncated'] = True
            break
        stats['files_scanned'] += 1
        source = read_source(path, stats)
        if source is None:
            continue
        pathname = path.relative_to(root).as_posix()
        path_terms = query.intersection(terms(pathname))
        document = Counter(term for term in terms(source) if term in query)
        keys = document.keys() | path_terms
        frequencies.update(keys)
        total_length += len(source)
        if keys:
            matches.append((pathname, source, path_terms, document))
    count = stats['files_scanned'] - stats['files_skipped']
    average_length = max(1, total_length / max(1, count))
    weights = {term: math.log1p((max(count, frequency) - frequency + .5) / (frequency + .5))
               for term, frequency in frequencies.items()}

    def score(match):
        path, source, path_terms, document = match
        factor = 1.2 * (.25 + .75 * len(source) / average_length)
        value = sum(weights[term] * 2.2 * hits / (hits + factor)
                    for term, hits in sorted(document.items()))
        value += 1.5 * sum(weights[term] for term in sorted(path_terms))
        return -value, path

    return sorted(matches, key=score)[:MAX_EXCERPTS], weights


def rank_windows(files, weights):
    windows = []
    for rank, (path, source, path_terms, _) in enumerate(files):
        lines = source.split('\n')
        if lines[-1:] == ['']:
            lines.pop()
        if not lines:
            continue
        hits = [set(terms(line)).intersection(weights) for line in lines]
        line_scores = [sum(weights[term] for term in sorted(found)) for found in hits]
        width = min(WINDOW, len(lines))
        candidates = {0} if path_terms else set()
        for index, score in enumerate(line_scores):
            if score:
                candidates.add(min(max(0, index - width // 2), len(lines) - width))
        for start in candidates:
            end = start + width
            unique = set().union(*hits[start:end])
            best_line = max(range(start, end), key=line_scores.__getitem__)
            score = (sum(weights[term] for term in sorted(unique)) + .55 * line_scores[best_line]
                     + .25 * sum(weights[term] for term in sorted(path_terms)) + .01 / (1 + rank))
            windows.append((-score, rank, path, start, end, best_line, lines))

    chosen = []
    for window in sorted(windows, key=lambda row: row[:6]):
        _, _, path, start, end, _, _ = window
        if any(path == row[2] and start < row[4] and row[3] < end for row in chosen):
            continue
        chosen.append(window)
        if len(chosen) == MAX_EXCERPTS:
            break
    return chosen


def encode(value):
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'))


def format_excerpt(window, available):
    _, _, path, start, end, best_line, lines = window
    for _ in range(WINDOW):
        excerpt = {'path': path, 'start_line': start + 1, 'end_line': end,
                   'text': '\n'.join(line[:200].rstrip('\r') for line in lines[start:end]),
                   'excerpt_truncated': end - start < window[4] - window[3]
                   or any(len(line) > 200 for line in lines[start:end])}
        if len(encode(excerpt)) <= available:
            return excerpt
        if end - start == 1:
            excerpt['text'] = excerpt['text'][:80]
            excerpt['excerpt_truncated'] = True
            if len(encode(excerpt)) <= available:
                return excerpt
            break
        if end - best_line > best_line - start + 1:
            end -= 1
        else:
            start += 1
    return None


def locate(root, query):
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or not 1 <= len(query) <= 600:
        raise ValueError('Provide a task workspace and a query of 1–600 characters with specific terms')
    query_terms = set(terms(query))
    if not query_terms:
        raise ValueError('The query needs specific issue terms')
    result = {'excerpts': [], 'files_scanned': 0, 'entries_visited': 0,
              'bytes_scanned': 0, 'files_skipped': 0, 'search_truncated': False}
    files, weights = rank_files(root, query_terms, result)
    windows = rank_windows(files, weights)
    for index, window in enumerate(windows):
        remaining = MAX_OUTPUT_BYTES - len(encode(result)) - 2
        excerpt = format_excerpt(window, remaining // (len(windows) - index))
        if excerpt is not None:
            result['excerpts'].append(excerpt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/workspace')
    parser.add_argument('--query', required=True)
    args = parser.parse_args()
    try:
        print(encode(locate(args.root, args.query)))
    except (OSError, ValueError) as error:
        print(encode({'error': str(error)[:240]}))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
