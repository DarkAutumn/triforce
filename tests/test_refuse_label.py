"""`lab.record.refuse_label`, the one edit every teacher aid makes to a recorded label."""
import pytest
import torch

from triforce.lab.record import refuse_label

ILLEGAL = float('-inf')


def rows(*probabilities) -> torch.Tensor:
    joint = torch.full((len(probabilities), 352), ILLEGAL)
    for row, some in zip(joint, probabilities):
        for action, p in some.items():
            row[action] = torch.tensor(p).log()
    return joint


def refusing(*actions) -> torch.Tensor:
    out = torch.zeros((len(actions), 352), dtype=torch.bool)
    for row, some in zip(out, actions):
        row[list(some)] = True
    return out


def test_a_refused_action_goes_and_the_rest_is_scaled_up():
    labels, mass = refuse_label(rows({0: 0.6, 1: 0.3, 2: 0.1}), refusing([0]))
    assert labels[0, 0] == ILLEGAL and mass[0] == pytest.approx(0.6)
    assert labels[0, 1].exp() == pytest.approx(0.75) and labels[0, 2].exp() == pytest.approx(0.25)
    assert torch.isinf(labels[0, 3:]).all(), "an illegal action stays illegal"


def test_a_row_left_alone_is_the_same_bit_for_bit_and_took_nothing():
    # Not normalised on purpose: nothing may be scaled where nothing is refused.
    joint = rows({0: 0.5, 1: 0.4}, {0: 0.5, 1: 0.4}, {0: 0.985, 1: 0.015}, {0: 1.0})
    labels, mass = refuse_label(joint, refusing([], [7], [0], [0]))
    assert torch.equal(labels, joint), "nothing refused, an illegal action refused, too little left, nothing left"
    assert torch.equal(mass, torch.zeros(4)) and mass.dtype == torch.float32


def test_how_little_may_be_left_is_the_callers():
    labels, mass = refuse_label(rows({0: 0.985, 1: 0.015}), refusing([0]), least=0.0)
    assert labels[0, 1].exp() == pytest.approx(1.0) and mass[0] == pytest.approx(0.985)
