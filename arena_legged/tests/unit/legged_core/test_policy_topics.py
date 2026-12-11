"""The policy runner takes its joint topics from parameters and checks the simulator step in hertz."""

from __future__ import annotations

import pytest
from arena_legged.params import PolicyRunnerParams
from arena_legged.policy_runner import validate_sim_tick

CONTROL_DT_S = 0.02


def test_policy_runner_defaults_are_not_simulator_specific() -> None:
    assert PolicyRunnerParams.JOINT_STATES_TOPIC.default == "joint_states"
    assert PolicyRunnerParams.JOINT_COMMANDS_TOPIC.default == "policy_controller/commands"


def test_mismatched_tick_names_both_rates_in_hertz() -> None:
    with pytest.raises(ValueError, match=r"50\.0 Hz.*30\.0 Hz"):
        validate_sim_tick(CONTROL_DT_S, 1.0 / 30.0)


@pytest.mark.parametrize("steps_per_tick", [1, 2, 4, 5, 10, 20])
def test_policy_period_spanning_whole_simulator_steps_is_accepted(steps_per_tick: int) -> None:
    validate_sim_tick(CONTROL_DT_S, CONTROL_DT_S / steps_per_tick)


@pytest.mark.parametrize("sim_tick_s", [CONTROL_DT_S * 2.0, CONTROL_DT_S / 6.5, CONTROL_DT_S * 0.15])
def test_policy_period_that_is_not_a_whole_number_of_steps_is_rejected(sim_tick_s: float) -> None:
    with pytest.raises(ValueError, match="whole multiple"):
        validate_sim_tick(CONTROL_DT_S, sim_tick_s)


def test_unset_sim_tick_is_rejected() -> None:
    with pytest.raises(ValueError, match="sim_tick_s"):
        validate_sim_tick(CONTROL_DT_S, 0.0)
