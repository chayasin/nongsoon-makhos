"""
Writes the two index pages that nobody should write by hand:

    python docs/make.py            docs/lab-notes/README.md and docs/engineering/code-map.md
    python docs/make.py --check    only says whether they are up to date (tests/test_docs.py does the same)

The index of the notes comes from the first lines of each note, the code map from the first sentence of each file.
"""
import ast
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NOTES, MAP = 'docs/lab-notes/README.md', 'docs/engineering/code-map.md'
FIELDS = ('Question', 'Answer', 'Status', 'Topic', 'Code', 'Search')
TOPICS = ('Engine', 'Network and training', 'Endgame tables', 'Trickster and beauty', 'Rival and levels', 'Web app')
FOLDERS = (
    ('makhos', 'Where the files are kept', None),
    ('makhos/engine', 'Strength: rules, exact endings, search, weights', 'python -m makhos.engine.NAME'),
    ('makhos/play', 'Fun: tricks, styles, opponents', 'python -m makhos.play.NAME'),
    ('makhos/learn', 'Training: games, positions, networks, books', 'python -m makhos.learn.NAME'),
    ('makhos/measure', 'Matches and counts: is it really better?', 'python -m makhos.measure.NAME'),
    ('makhos/web', 'The page of the Python engine, for this PC', 'python -m uvicorn makhos.web.server:app --port 8000'),
    ('makhos/web/static', 'What that page loads', None),
    ('engine/src', 'The Rust engine: as a program and in the browser', 'cargo build, see docs/engineering/workflow.md'),
    ('engine', 'Checks that Rust and Python play alike', 'python engine/NAME.py'),
    ('engine/web', 'The engine in a page', None),
    ('makhos/neural', 'The first approach (networks with tree search), kept apart', 'python -m makhos.neural.NAME'),
    ('docs', 'Documents', 'python docs/make.py'),
)


def read(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return f.read()


def head(path):
    """{field: text} from the first lines of a lab note, and its title."""
    text = read(path)
    found = dict(re.findall(r'^- \*\*(\w+):\*\* (.+)$', text.split('\n\n', 2)[1], re.M))
    return dict(found, title=re.match(r'# \d+\. (.+)', text)[1])


def notes():
    """{number: head} of all notes."""
    return {os.path.basename(p)[:2]: dict(head(os.path.relpath(p, ROOT)), file=os.path.basename(p)) for p in sorted(glob.glob(os.path.join(ROOT, 'docs/lab-notes/[0-9]*.md')))}


def index():
    found, out = notes(), [read('docs/lab-notes/about.md').rstrip(), '']
    for topic in TOPICS:
        out += [f'## {topic}', '', '| Note | About | Answer | Status |', '|---|---|---|---|']
        out += [f"| [{n}]({x['file']}) | {x['title']} | {x['Answer']} | {x['Status']} |" for n, x in found.items() if x['Topic'] == topic] + ['']
    return '\n'.join(out)


def says(path):
    """The first sentence of a file about itself."""
    text = read(path)
    if path.endswith('.py'):
        words = ast.get_docstring(ast.parse(text)) or ''
    else:
        mark = '#' if path.endswith('.sh') else '//[!/]?'
        words = '\n'.join(re.findall(rf'\A(?:#!.*\n)?((?:\s*{mark}.*\n)+)', text)[:1])
        words = re.sub(rf'(?m)^\s*{mark} ?', '', words)
    words = re.sub(r'\s+', ' ', words.strip().split('\n\n')[0])
    end = re.search(r'(?<=[^.])[.?!](?= [A-Z0-9(]|$)|:(?= (?:python|node|cargo) )', words)
    words = (words[:end.end()] if end else words).rstrip(':').replace('|', '/')
    return words if len(words) <= 190 else words[:190].rsplit(' ', 1)[0] + ' ...'


def runs(path):
    return path.endswith('.py') and re.search(r"(?m)^if __name__ == ['\"]__main__['\"]", read(path)) is not None


def code_map():
    files = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True, encoding='utf-8').split('\n')
    files = [f for f in files if os.path.exists(os.path.join(ROOT, f))]
    out = ['# Code map', '', 'One line for each file, written by `python docs/make.py` from its first sentence. **(run)**: can be started by itself; `--help` lists the options.',
           'Tests are in `tests/`, one file for each topic: `tests/test_styles.py` tests `makhos/play/styles.py`.', '']
    for folder, about, start in FOLDERS:
        inside = [f for f in files if os.path.dirname(f) == folder and f.endswith(('.py', '.rs', '.js', '.mjs', '.sh')) and not f.endswith('__init__.py')]
        if not inside:
            continue
        out += [f'## `{folder}/`: {about}', ''] + ([f'Start: `{start}`', ''] if start else [])
        out += [f"- `{os.path.basename(f)}`{' (run)' if runs(f) else ''} {says(f)}" for f in inside] + ['']
    return '\n'.join(out)


PAGES = {NOTES: index, MAP: code_map}


def main():
    late = []
    for path, make in PAGES.items():
        new = make().rstrip() + '\n'
        full = os.path.join(ROOT, path)
        if not os.path.exists(full) or read(path) != new:
            late.append(path)
            if '--check' not in sys.argv:
                with open(full, 'w', encoding='utf-8', newline='\n') as f:
                    f.write(new)
    print('out of date:' if '--check' in sys.argv else 'written:', ', '.join(late) or 'nothing')
    return bool(late and '--check' in sys.argv)


if __name__ == '__main__':
    sys.exit(main())
