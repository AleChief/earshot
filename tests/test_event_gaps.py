"""a gap asked between the events of an action ("three knocks, 400 ms apart") is played, also by a design that has
recordings of the whole action with a timing of their own"""
import numpy as np
import pytest

from earshot.make import make, make_set


@pytest.mark.parametrize('want,events,gap', [
    ('three knocks, 400 ms apart', 3, 0.4), ('two knocks on the table, 600 ms apart', 2, 0.6),
    ('four footsteps on gravel, 400 ms apart', 4, 0.4), ('two dog barks, 1 second apart', 2, 1.0)])
def test_a_gap_between_the_events_of_a_recorded_action_is_kept(tmp_path, want, events, gap):
    """a knock and a walk have recordings of the whole action, with a timing of their own: a gap asked for is played"""
    res = make(want, out=str(tmp_path / 'k.wav'))
    t = res['takes'][0]
    assert t['checks']['ok'] and t['performance']['events'] == events
    assert 1 / t['performance']['pace'] == pytest.approx(gap, rel=0.02)
    assert np.mean(np.diff(t['events_s'])) == pytest.approx(gap, rel=0.1)


def test_a_gap_no_hand_keeps_is_held_and_said(tmp_path):
    close = make('three knocks, 50 ms apart', out=str(tmp_path / 'c.wav'))
    assert '3 knocks 0.12 s apart, not the 0.05 s asked (knocks cannot follow closer' in close['summary']
    far = make('three knocks, 3 seconds apart', out=str(tmp_path / 'f.wav'))
    assert '3 knocks 1.5 s apart, not the 3 s asked (knocks further apart' in far['summary']
    for want in ('three knocks, 400 ms apart', 'a single knock, 50 ms apart'):
        assert 'apart, not' not in make(want, out=str(tmp_path / 'n.wav'))['summary']


def test_a_gap_is_kept_in_a_set(tmp_path):
    res = make_set({'sounds': [{'name': 'knocks', 'want': 'three knocks, 400 ms apart'},
                               {'name': 'claps', 'want': 'three claps, 400 ms apart'}]}, str(tmp_path / 's'))
    one = {w: make(w, out=str(tmp_path / 'o.wav'))['takes'][0]['dur_s']
           for w in ('three knocks, 400 ms apart', 'three claps, 400 ms apart')}
    assert [s['dur_s'] for s in res['sounds']] == pytest.approx(list(one.values()), abs=0.02)
