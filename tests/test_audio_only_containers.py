"""a .webm, .mp4 or .mov that holds only sound is an audio file to the MCP tools and the Gemini context, as it is to
timeline() itself: the extension does not make it a film. Silent media, so no model is asked for"""
import json
import subprocess

import pytest

from earshot import audio, config, extras, llm, mcp_server

SOUND = ['-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo:d=3']
PICTURE = ['-f', 'lavfi', '-i', 'color=c=red:s=64x64:r=10:d=1.5,tpad=stop_duration=1.5:color=blue']


@pytest.fixture(autouse=True)
def _offline(tmp_path, monkeypatch):
    for k in ('HOME', 'EMB_CACHE', 'DEC_CACHE'):
        monkeypatch.setattr(config, k, str(tmp_path / 'cache' / k.lower()))
    monkeypatch.setattr(extras, 'check', lambda name: None)     # the fast tests run without the listen extra


def _media(path, *args):
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *args, str(path)], check=True, capture_output=True)
    return str(path)


def _result(text):
    return json.loads(text.split('JSON: ', 1)[1])


@pytest.mark.parametrize('ext', ['webm', 'mp4', 'mov'])
def test_timeline_and_sheet_take_a_container_with_sound_only(tmp_path, ext):
    f = _media(tmp_path / f'voice.{ext}', *SOUND)
    assert audio.probe(f)['has_video'] is False
    r = _result(mcp_server.tool_timeline(f, detail='low', full=True))
    assert r['video'] is None and r['duration'] == pytest.approx(3.0, abs=0.05)
    assert mcp_server.tool_sheet(f, detail='low', include_image=False, out_png=str(tmp_path / 's.png')).startswith('PNG: ')


def test_a_film_still_brings_its_own_picture(tmp_path):
    f = _media(tmp_path / 'film.mp4', *PICTURE, *SOUND, '-pix_fmt', 'yuv420p')
    r = _result(mcp_server.tool_timeline(f, detail='low', full=True))
    assert r['video'] == f and r['cuts'] == [pytest.approx(1.5, abs=0.11)]


@pytest.mark.parametrize('with_timeline', [False, True])
def test_the_gemini_context_has_no_note_about_a_picture_that_is_not_there(tmp_path, with_timeline):
    f = _media(tmp_path / 'voice.webm', *SOUND)
    clip = {'seconds': 3.0, 'start': 0.0, 'end': 3.0, 'file_duration': 3.0, 'codec': 'mp3 mono 64 kbps'}
    text, notes = llm.context(f, clip, with_timeline=with_timeline)
    assert notes == [] and ('listening transcript' in text) == with_timeline
