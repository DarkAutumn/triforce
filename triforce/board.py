"""The speedrun board's timing (the owner, Nov 23; ``scripts/speedrun.py``, ``triforce land``): from the first frame
Link can be controlled on the overworld in 0:0x77 to the frame Zelda holds him, at the NTSC NES's frame rate.

``clock`` and ``NES_FPS`` need nothing built (``speedrun.py fetch`` times the board's runs with them); ``board_span``
and ``board_time`` play a replay on the emulator (``triforce._native``, imported when they run)."""

NES_FPS = 39375000 / 655171          # 60.0988...: the NTSC NES's frame rate
START_SCAN = 60_000                  # frames searched for the start (power on to control takes about 5,000-35,000)
END_SCAN = 4_000                     # frames before a win's last frame searched for the touch of Zelda


def clock(seconds: float) -> str:
    """``41:36.123`` or ``1:02:03.456``."""
    hours, rest = divmod(float(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f'{int(hours)}:{int(minutes):02d}:{secs:06.3f}' if hours else f'{int(minutes)}:{secs:06.3f}'


def board_span(data: bytes, frames: int, finished: bool) -> tuple:
    """(start, end) frame counts, the board's rule: start = frames run when the game is first in play in 0:0x77
    (None when the replay never is: a segment), end = frames run when Zelda first holds Link (None when the run did
    not end the game).  Read from the game's RAM as the replay plays: the start is the first frame after which
    ``GameMode`` ($12) is 5 with ``CurLevel`` 0 and ``RoomId`` $77; the end the first frame after which Zelda
    (object slot 1) is in state 1 with Link halted (``ObjState`` $AC = $40) in 9:0x32."""
    from . import _native  # pylint: disable=import-outside-toplevel
    player = _native.ReplayPlayer(data)
    start = end = None
    player.seek(0)
    while player.frame < min(frames, START_SCAN) and player.step(1):
        ram = player.ram()
        if ram[0x12] == 5 and ram[0x10] == 0 and ram[0xEB] == 0x77:
            start = player.frame
            break
    if finished:
        player.seek(max(0, frames - END_SCAN))
        while player.step(1):
            ram = player.ram()
            if ram[0x10] == 9 and ram[0xEB] == 0x32 and ram[0xAD] == 1 and ram[0xAC] == 0x40:
                end = player.frame
                break
    return start, end


def board_time(data: bytes) -> dict:
    """A replay's time by the board's rule: version, route, golden, ending (``end`` when it ended the game), frames,
    the board's start and end frames (``board_span``), the frames played between and their ``seconds``; a run that
    did not end the game is timed from its start to its last frame."""
    from . import _native  # pylint: disable=import-outside-toplevel
    replay = _native.Replay(data)
    found = replay.meta
    finished = str(replay.ending) == 'win' and 'game ended' in str(found.get('ending', ''))
    start, end = board_span(data, replay.frames, finished)
    played = (end if end is not None else replay.frames) - (start or 0)
    return {'version': str(found.get('triforce', '')), 'route': str(found.get('route', '')),
            'golden': str(found.get('golden', '')) == 'True', 'ending': 'end' if finished else str(replay.ending),
            'frames': replay.frames, 'start_frame': start, 'end_frame': end, 'played_frames': played,
            'seconds': played / NES_FPS}
