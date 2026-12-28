"""The documents: links work, index and code map are up to date, every lab note begins with the same lines."""
import glob
import importlib.util
import os
import posixpath
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
spec = importlib.util.spec_from_file_location('docs_make', os.path.join(ROOT, 'docs', 'make.py'))
make = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make)

PAGES = sorted(os.path.relpath(p, ROOT).replace(os.sep, '/') for pattern in ('*.md', 'docs/**/*.md', 'models/*.md')
               for p in glob.glob(os.path.join(ROOT, pattern), recursive=True))
def anchors(text):
    """The names under which the headings of a page can be linked, as GitHub makes them."""
    found = set()
    for h in re.findall(r'^#+ (.+)$', re.sub(r'(?ms)^```.*?^```', '', text), re.M):
        h = re.sub(r'\[([^]]*)\]\([^)]*\)', r'\1', h).strip().lower()
        found.add(re.sub(r'[^\w\- \u0e00-\u0e7f]', '', h).replace(' ', '-'))
    return found


@pytest.mark.parametrize('page', PAGES)
def test_links_lead_somewhere(page):
    text = re.sub(r'(?ms)^```.*?^```|`[^`\n]*`', '', make.read(page))
    dead = []
    for url in re.findall(r'\]\(([^)\s]+)\)', text):
        if re.match(r'[a-z]+:', url):
            continue
        path, _, name = url.partition('#')
        target = posixpath.normpath(posixpath.join(posixpath.dirname(page), path)) if path else page
        if not os.path.exists(os.path.join(ROOT, target)) or name and target.endswith('.md') and name not in anchors(make.read(target)):
            dead.append(url)
    assert not dead


@pytest.mark.parametrize('page', make.PAGES)
def test_made_pages_are_up_to_date(page):
    assert make.read(page) == make.PAGES[page]().rstrip() + '\n', 'run: python docs/make.py'


def test_every_file_says_what_it_is():
    assert not re.findall(r'(?m)^- `[^`]+`(?: \(run\))? *$', make.read(make.MAP))


def test_lab_notes_begin_alike():
    names = [os.path.basename(p)[:2] for p in glob.glob(os.path.join(ROOT, 'docs/lab-notes/[0-9]*.md'))]
    assert len(names) == len(set(names)), 'two notes with one number'
    for number, note in make.notes().items():
        assert set(make.FIELDS) <= set(note), number
        assert note['Topic'] in make.TOPICS, number
