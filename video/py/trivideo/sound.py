"""A scene's sound made ready: its narration, its background song and its replays' own sound (`video/view.py` plays
it, `video/render.py` writes it into the movie)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from trivideo import music, scenes, voice


@dataclass
class Sound:
    """A scene's sound made ready (each cue's snippet, the background song captured, each replay's own sound), before
    it is mixed for a length."""
    cues: list
    paths: list
    song: scenes.BackgroundSong | None
    games: list = field(default_factory=list)  # each replay's own sound from the scene's frame 0 (float samples)
    warnings: list[str] = field(default_factory=list)
    voice_note: str = ''
    cue_report: list[str] = field(default_factory=list)

    def mix(self, picture_frames: int) -> tuple[bytes | None, int, list[str]]:
        """(PCM or None, the scene's length in frames, the mix's warnings)."""
        if not self.cues and self.song is None and not self.games:
            return None, picture_frames, []
        song, games = self.song, self.games

        def under(n: int):
            out = music.render(song, n) if song is not None else np.zeros(n, dtype=np.float32)
            for game in games:
                out[:min(n, len(game))] += game[:n]
            return out

        return voice.mix(self.cues, self.paths, picture_frames, under)


def prepare_sound(spec: scenes.Spec, with_voice: bool, with_song: bool, with_game: bool, progress,
                  horizon: int | None = None) -> Sound:
    """The scene's narration (each cue's recording or the stand-in voice), its background song and its replays' own
    sound, made or read from disk; to `horizon` (`scenes.schedule`: the replays read only that far, a cue at a place
    past it left out)."""
    made = Sound([], [], spec.background_song if with_song else None)
    cues = scenes.timed_cues(spec, horizon) if with_voice else []
    if cues:
        directory = voice.voice_dir(spec.name)
        before = {p.name for p in directory.iterdir()} if directory.is_dir() else set()
        progress(f'speaking {len(cues)} cues')
        try:
            made.paths, made.warnings = voice.speak(spec.name, cues,
                                                    progress=lambda done, of: progress(f'speaking {done} of {of}'))
            made.cues = cues
            for cue, p in zip(cues, made.paths):
                used = bool(cue.file) and (voice.VIDEO_DIR / cue.file).is_file()
                status = 'file' if used else 'cached' if p.name in before else 'spoken'
                made.cue_report.append(f'cue {cue.stamp} (line {cue.line}): {voice.duration_of(p):.2f} s, {status}')
        except voice.VoiceError as error:
            made.voice_note = f'no voice: {str(error).splitlines()[0]}'
            made.warnings.append(str(error))
    if made.song is not None:
        song = made.song.song
        progress(f'capturing the {song} song' if not music.capture_path(song).is_file() else '')
        music.capture(song)
        made.cue_report.append(f'background song: {song}, volume {made.song.volume}, '
                               f'{"looping" if made.song.loop else "once"}')
    sched = scenes.schedule(spec, horizon) if with_game else None
    for cname, items in spec.canvases.items() if with_game else []:
        for i, item in enumerate(items):
            if item.sound is None or (cname, i) in sched.beyond:
                continue
            progress(f'the sound of {Path(item.replay).stem}')
            made.games.append(scenes.game_sound(spec.path, item, sched.items.get((cname, i)), horizon))
            s = item.sound
            parts = [name for name, on in (('music', s.music), ('effects', s.effects),
                                           ('low-health beep', s.low_health_beep)) if on]
            made.cue_report.append(f'game sound of {item.name or Path(item.replay).stem}: '
                                   f'{", ".join(parts) or "nothing"}, volume {s.volume}')
    progress('')
    return made
