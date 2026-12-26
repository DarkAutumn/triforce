"""Module constants and exception classes of `triforce._native` (route helpers: tests/test_game_map.py)."""

from triforce import _native as native


def test_constants():
    assert native.FRAME_SHAPE == (240, 256, 3)
    assert native.OBS_SCHEMA_VERSION == 14 and native.OLDEST_OBS_SCHEMA == 14
    assert native.ACTION_SCHEMA_VERSION == 5 and native.OLDEST_ACTION_SCHEMA == 4
    assert native.FORM_NAMES == ('', 'SPLIT', 'WAND', 'WAND-SPLIT') and native.FORM_KINDS == ('SWORD', 'BEAMS')
    # The magic wand's schemas and keys: a 100% task's alone, beside the numbers and the layout every other task has.
    assert native.SWORD_FORMS == 2 and native.WAND_ACTION_SCHEMA == 6 and native.WAND_OBS_SCHEMA == 15
    assert {k: v['shape'] for k, v in native.WAND_OBS_SPEC.items()} == {
        'wand': (len(native.WAND_FEATURES),), 'entity_wand': (12, len(native.ENTITY_WAND_FEATURES))}
    assert not set(native.WAND_OBS_SPEC) & set(native.OBS_SPEC)
    spec = native.OBS_SPEC
    assert list(spec) == ['room_id', 'room_state', 'link', 'entity_types', 'entity_features', 'grid', 'history',
                          'objective', 'target', 'action_mask', 'entity_rel', 'entity_contact', 'entity_threat',
                          'chase', 'entity_chase', 'entity_shooter', 'entity_wizzrobe']
    assert spec['entity_rel']['shape'] == (12, len(native.ENTITY_REL_FEATURES))
    assert spec['entity_contact']['shape'] == (12, len(native.ENTITY_CONTACT_FEATURES))
    assert spec['entity_threat']['shape'] == (12, len(native.ENTITY_THREAT_FEATURES))
    assert spec['chase']['shape'] == (len(native.CHASE_FEATURES),)
    assert spec['entity_chase']['shape'] == (12, len(native.ENTITY_CHASE_FEATURES))
    assert spec['entity_shooter']['shape'] == (12, len(native.ENTITY_SHOOTER_FEATURES))
    assert spec['entity_wizzrobe']['shape'] == (12, len(native.ENTITY_WIZZROBE_FEATURES))
    assert spec['entity_wizzrobe']['low'] == -1.0 and spec['entity_wizzrobe']['high'] == 1.0
    assert spec['room_state']['shape'] == (len(native.ROOM_STATE_FEATURES),)
    assert spec['link']['shape'] == (len(native.LINK_FEATURES),)
    assert spec['entity_features']['shape'] == (native.NUM_ENTITY_SLOTS, len(native.ENTITY_FEATURES))
    assert spec['history']['shape'] == (len(native.HISTORY_FEATURES),)
    assert spec['objective']['shape'] == (len(native.OBJECTIVE_FEATURES),)
    assert spec['target']['shape'] == (len(native.TARGET_FEATURES),)
    assert spec['target']['low'] == -1.0 and spec['target']['high'] == 1.0
    assert spec['action_mask'] == {'shape': (native.MASK_SIZE,), 'vocab': None, 'dtype': 'bool', 'low': 0.0,
                                   'high': 1.0}
    assert spec['room_id']['vocab'] == native.ROOM_VOCAB and spec['room_id']['dtype'] == 'int64'
    assert spec['grid']['vocab'] == native.NUM_TILE_CLASSES
    assert native.INTERRUPTS[0] == 'none' and 'damage' in native.INTERRUPTS
    assert 'reward-terminal-success' in native.REWARD_TERMS
    assert native.OUTCOMES == ('success', 'hard-failure', 'soft-failure', 'neutral')
    assert native.CHEAT_ITEMS == ('bombs', 'keys', 'rupees')
    assert native.ACTION_KINDS[0] == 'MOVE' and len(native.DIRECTIONS) == 8 and native.DURATIONS == (4, 8, 16, 32)
    assert native.WAIT_DURATIONS == (0, 4, 8, 16)


def test_exception_classes():
    bases = {
        native.InvalidActionError: ValueError,
        native.StartStateError: ValueError,
        native.ConfigError: ValueError,
        native.StateFormatError: ValueError,
        native.UnclassifiedEndingError: RuntimeError,
        native.RenderDisabledError: RuntimeError,
        native.EpisodeFinishedError: RuntimeError,
        native.RomError: Exception,
    }
    for cls, base in bases.items():
        assert issubclass(cls, base), cls
        assert cls.__module__ == 'triforce._native'
