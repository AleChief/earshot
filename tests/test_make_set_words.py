"""a set reads the numbers said in a sound's `want` as a single `make` reads them (docs/MAKE.md, "A whole set")"""
import os

import pytest

from earshot.make import make, make_set


def _set(tmp_path, **entry):
    return make_set({'sounds': [{'name': 'x', **entry}]}, str(tmp_path / 'set'))['sounds']


def test_a_count_of_separate_things_is_that_many_files(tmp_path):
    rows = _set(tmp_path, want='five coin pickups')
    assert [r['name'] for r in rows] == [f'x_{i}' for i in range(1, 6)]
    one = make('five coin pickups', str(tmp_path / 'm.wav'))
    assert [r['dur_s'] for r in rows] == [t['dur_s'] for t in one['takes']]
    assert all(os.path.isfile(tmp_path / 'set' / r['file']) for r in rows)


@pytest.mark.parametrize('entry,files', [
    ({'want': 'five coin pickups', 'n': 2}, 2),         # the entry's own n wins over the words, as before
    ({'want': 'five coin pickups', 'n': 1}, 1),
    ({'want': '3 variations of a coin pickup'}, 3),
    ({'want': 'four knocks on the table'}, 1),          # a counted action is one file of that many events
    ({'want': 'five coin pickups', 'events': 3}, 1),
    ({'want': 'level 2 complete'}, 1)])
def test_what_does_not_count_files(tmp_path, entry, files):
    assert len(_set(tmp_path, **entry)) == files


def test_a_ceiling_shortens_only_a_longer_design(tmp_path):
    assert _set(tmp_path, want='a chime under 300 ms')[0]['dur_s'] == pytest.approx(0.3, abs=0.005)
    plain = _set(tmp_path, want='a chime')[0]['dur_s']
    assert plain > 0.3 and _set(tmp_path, want='a chime under 5 seconds')[0]['dur_s'] == pytest.approx(plain)
    assert _set(tmp_path, want='a chime under 300 ms', dur=0.5)[0]['dur_s'] == pytest.approx(0.5, abs=0.03)
