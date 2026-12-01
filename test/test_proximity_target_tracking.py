"""Outward jump, cache and recovery regressions (no ROS processes)."""
from types import SimpleNamespace
import pytest
from rmp_camera.proximity_target_tracking import DistanceJumpGuard, TargetCandidate


def c(distance, stamp, source='dynamic'):
    return TargetCandidate(source, SimpleNamespace(distance_m=distance), stamp)


def acquired():
    g = DistanceJumpGuard()
    assert g.select(c(.2, 100.), 100.)[0] is not None
    return g


@pytest.mark.parametrize('source', ['static', 'dynamic', 'human'])
def test_short_body_spike_is_pending_until_hand_returns(source):
    g = acquired()
    for t in [100.1, 100.2, 100.78]:
        chosen, report = g.select(c(.68, t, source), t)
        assert chosen is None and report['status'] == 'target_jump_pending'
    hand = c(.24, 100.79, source)
    assert g.select(hand, 100.79)[0] is hand


def test_real_far_move_is_accepted_after_point_eight_seconds():
    g = acquired()
    for t in [100.1, 100.4, 100.8]:
        assert g.select(c(.68, t), t)[0] is None
    far = c(.69, 100.9, 'static')
    chosen, report = g.select(far, 100.9)
    assert chosen is far and report['status'] == 'target_far_confirmed'
    assert g.reference == .69


def test_repeated_cache_never_confirms_and_deadline_releases_reference():
    g = acquired()
    far = c(.68, 100.1, 'static')
    for t in [100.1, 100.3, 100.7, 100.9]:
        chosen, report = g.select(far, t)
        assert chosen is None
    assert report['status'] == 'target_confirmation_insufficient'
    assert g.reference is None
    assert g.select(far, 101.)[0] is None
    assert g.select(c(.68, 101.1, 'static'), 101.1)[0] is not None


def test_static_two_query_results_can_confirm_at_deadline_without_counting_repeats():
    g = acquired()
    assert g.select(c(.68, 100.1, 'static'), 100.1)[0] is None
    assert g.select(c(.68, 100.6, 'static'), 100.6)[1]['confirmations'] == 2
    chosen, report = g.select(c(.68, 100.6, 'static'), 100.9)
    assert chosen is not None and not report['observation_is_new']
    assert g.last_new_at == 100.6


def test_closer_object_and_small_changes_are_immediate():
    g = acquired()
    for value, t in [(.25, 100.1), (.08, 100.2), (.15, 100.3)]:
        candidate = c(value, t)
        assert g.select(candidate, t)[0] is candidate


def test_threshold_is_inclusive():
    assert acquired().select(c(.3, 100.1), 100.1)[0] is None
    assert acquired().select(c(.299, 100.1), 100.1)[0] is not None


def test_source_change_with_similar_distance_is_immediate():
    g = acquired()
    for source, t in [('static', 100.1), ('human', 100.2), ('dynamic', 100.3)]:
        assert g.select(c(.22, t, source), t)[0] is not None


def test_missing_observations_forget_anchor_without_restarting_wait_forever():
    g = acquired()
    assert g.select(None, 100.5)[0] is None
    assert g.select(None, 101.1)[0] is None
    assert g.reference is None
    assert g.select(c(.8, 101.2), 101.2)[0] is not None


def test_missing_observations_during_pending_break_confirmation_not_deadline():
    g = acquired()
    g.select(c(.68, 100.1), 100.1)
    g.select(c(.68, 100.3), 100.3)
    g.select(None, 100.5)
    chosen, report = g.select(c(.68, 100.9), 100.9)
    assert chosen is None and report['status'] == 'target_confirmation_insufficient'
    assert g.reference is None


def test_unstable_far_candidates_do_not_extend_deadline():
    g = acquired()
    g.select(c(.68, 100.1), 100.1)
    g.select(c(.68, 100.5), 100.5)
    chosen, report = g.select(c(1.2, 100.9), 100.9)
    assert chosen is None and report['status'] == 'target_confirmation_insufficient'
    assert g.reference is None


def test_cached_good_frame_does_not_keep_reference_alive():
    g = acquired()
    assert g.select(c(.2, 100.), 100.5)[0] is not None
    assert g.select(c(.2, 100.), 101.1)[0] is None
    assert g.reference is None


def test_source_labels_on_same_stamp_do_not_make_distinct_confirmations():
    g = acquired()
    g.select(c(.68, 100.1), 100.1)
    chosen, report = g.select(c(.68, 100.1, 'human'), 100.9)
    assert chosen is None and report['confirmations'] == 1


def test_clock_rewind_and_explicit_reset():
    g = acquired()
    assert g.select(c(.8, 10.), 10.)[0] is not None
    g.clear()
    assert g.select(c(1.2, 10.1), 10.1)[0] is not None


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -.1])
def test_invalid_distance_never_published(value):
    assert acquired().select(c(value, 100.1), 100.1)[0] is None


def test_four_sensors_have_independent_state():
    guards = [DistanceJumpGuard() for _ in range(4)]
    for i, g in enumerate(guards):
        g.select(c(.2+i*.1, 100.), 100.)
    assert guards[0].select(c(.7, 100.1), 100.1)[0] is None
    assert guards[3].select(c(.52, 100.1), 100.1)[0] is not None


def pending_two():
    g = acquired()
    g.select(c(.68, 100.1), 100.1)
    g.select(c(.69, 100.3), 100.3)
    assert g.confirmations == 2
    return g


def test_short_tf_outage_preserves_evidence_but_never_emits_a_distance():
    g = pending_two()
    chosen, report = g.select(None, 100.4, tf_unavailable=True)
    assert chosen is None and report['tf_gap_status'] == 'preserved'
    assert report['confirmations'] == 2 and g.pending_since == 100.1
    chosen, report = g.select(c(.70, 100.5), 100.5)
    assert chosen is None and report['tf_gap_status'] == 'recovered'
    assert report['confirmations'] == 3
    assert g.select(c(.70, 100.5), 100.9)[1]['status'] == 'target_far_confirmed'


def test_cached_candidate_cannot_recover_tf_gap_or_complete_confirmation():
    g = pending_two()
    g.select(None, 100.75, tf_unavailable=True)
    chosen, report = g.select(c(.69, 100.3), 100.9)
    assert chosen is None and report['status'] == 'target_confirmation_insufficient'
    assert report['tf_gap_status'] == 'waiting_new_observation'
    assert not report['observation_is_new'] and g.reference is None


@pytest.mark.parametrize('resume', [100.60001, 101.])
def test_tf_outage_exceeding_grace_clears_evidence_even_without_missing_ticks(resume):
    g = pending_two()
    g.select(None, 100.4, tf_unavailable=True)
    _, report = g.select(c(.70, resume), resume)
    assert report['tf_gap_status'] == 'expired' and report['confirmations'] == 1
    assert g.pending_since == (100.1 if resume < 100.9 else None)


def test_tf_gap_grace_boundary_is_inclusive():
    g = pending_two()
    g.select(None, 100.4, tf_unavailable=True)
    _, report = g.select(c(.70, 100.6), 100.6)
    assert report['tf_gap_status'] == 'recovered' and report['confirmations'] == 3


def test_repeated_tf_failures_do_not_restart_grace_window():
    g = pending_two()
    g.select(None, 100.4, tf_unavailable=True)
    assert g.select(None, 100.55, tf_unavailable=True)[1]['confirmations'] == 2
    _, report = g.select(None, 100.61, tf_unavailable=True)
    assert report['tf_gap_status'] == 'expired' and report['confirmations'] == 0


def test_cached_recovery_does_not_restart_grace_window():
    g = pending_two()
    g.select(None, 100.4, tf_unavailable=True)
    assert g.select(c(.69, 100.3), 100.5)[1]['tf_gap_status'] == 'waiting_new_observation'
    _, report = g.select(c(.69, 100.61), 100.61)
    assert report['tf_gap_status'] == 'expired' and report['confirmations'] == 1


def test_a_different_far_surface_discards_pre_outage_confirmations():
    g = pending_two()
    g.select(None, 100.4, tf_unavailable=True)
    _, report = g.select(c(.95, 100.5, 'static'), 100.5)
    assert report['tf_gap_status'] == 'candidate_changed'
    assert report['confirmations'] == 1 and g.pending_distance == .95
    assert g.pending_since == 100.1


def test_non_tf_failure_cancels_tf_preservation_immediately():
    g = pending_two()
    g.select(None, 100.4, tf_unavailable=True)
    _, report = g.select(None, 100.45)
    assert report['confirmations'] == 0 and report['tf_gap_status'] == 'reset_non_tf'
    assert g.select(c(.70, 100.5), 100.5)[1]['confirmations'] == 1


def test_tf_failure_at_deadline_still_expires_without_a_held_value():
    g = pending_two()
    g.select(None, 100.85, tf_unavailable=True)
    chosen, report = g.select(None, 100.9, tf_unavailable=True)
    assert chosen is None and report['status'] == 'target_confirmation_insufficient'
    assert g.reference is None


def test_setting_zero_restores_immediate_tf_reset():
    g = DistanceJumpGuard(tf_gap_s=0.)
    g.select(c(.2, 100.), 100.)
    g.select(c(.68, 100.1), 100.1)
    assert g.select(None, 100.2, tf_unavailable=True)[1]['confirmations'] == 0


@pytest.mark.parametrize('value', [-.1, float('nan'), float('inf')])
def test_invalid_tf_gap_configuration_is_rejected(value):
    with pytest.raises(ValueError):
        DistanceJumpGuard(tf_gap_s=value)


def test_replay_of_logged_72_second_tf_reset_can_keep_prior_confirmations():
    # Recorded order: new observations, one missing TF tick, one new result,
    # then the same cached frame until the original 0.8-second deadline.
    for grace, expected in [(0., 'target_confirmation_insufficient'), (.2, 'target_far_confirmed')]:
        g = DistanceJumpGuard(tf_gap_s=grace)
        g.select(c(.275, 71.8), 71.8)
        g.select(c(.662, 71.9, 'static'), 71.927)
        g.select(c(.491, 72.), 72.086)
        g.select(c(.544, 72.13), 72.228)
        g.select(None, 72.234, tf_unavailable=True)
        g.select(c(.546, 72.27), 72.411)
        chosen, report = g.select(c(.546, 72.27), 72.775)
        assert report['status'] == expected
        assert (chosen is not None) == (grace > 0)


def test_three_fresh_cloud_observations_allow_outward_ramp_before_deadline():
    g = acquired()
    assert g.select(c(.32, 100.1), 100.1)[0] is None
    hit, report = g.select(c(.44, 100.2), 100.2)
    assert hit is not None and hit.hit.distance_m == .44
    assert report['status'] == 'target_motion_confirmed'
    assert report['motion_samples'] == 3
    assert report['motion_speed_mps'] == pytest.approx(1.2)
    assert report['motion_residual_m'] == pytest.approx(0.)


@pytest.mark.parametrize('source', ['static', 'dynamic', 'human'])
def test_step_to_far_constant_surface_does_not_early_accept(source):
    g = acquired()
    for t in [100.1, 100.2, 100.3, 100.4]:
        assert g.select(c(.65, t, source), t)[0] is None


def test_cloud_source_label_alone_does_not_allow_early_acceptance():
    g = acquired()
    g.select(c(.65, 100.1), 100.1)
    g.select(c(.70, 100.2), 100.2)
    # A bad initial jump cannot be forgotten by sliding the history window.
    assert g.select(c(.75, 100.3), 100.3)[0] is None


def test_cached_results_do_not_fill_three_motion_observations():
    g = acquired()
    frame = c(.32, 100.1)
    for t in [100.1, 100.2, 100.3]:
        assert g.select(frame, t)[0] is None
    hit, report = g.select(c(.44, 100.4), 100.4)
    assert hit is None and report['motion_status'] == 'inconsistent_motion'


@pytest.mark.parametrize('kind', ['source_change', 'static', 'long_gap', 'stale', 'reversed', 'acceleration'])
def test_ambiguous_motion_keeps_existing_wait(kind):
    g = acquired()
    if kind == 'static':
        g = DistanceJumpGuard()
        g.select(c(.2, 100., 'static'), 100.)
    source = 'static' if kind == 'static' else 'dynamic'
    g.select(c(.32, 100.1, source), 100.1)
    if kind == 'source_change':
        candidate, now = c(.44, 100.2, 'human'), 100.2
    elif kind == 'long_gap':
        candidate, now = c(.8, 100.6), 100.6
    elif kind == 'stale':
        candidate, now = c(.44, 100.2), 100.5
    elif kind == 'reversed':
        candidate, now = c(.31, 100.2), 100.2
    elif kind == 'acceleration':
        candidate, now = c(.35, 100.3), 100.3
    else:
        candidate, now = c(.44, 100.2, source), 100.2
    hit, report = g.select(candidate, now)
    assert hit is None and report['status'] == 'target_jump_pending'


def test_short_tf_gap_can_preserve_motion_but_non_tf_failure_breaks_it():
    for tf_failure in [True, False]:
        g = acquired()
        g.select(c(.32, 100.1), 100.1)
        g.select(None, 100.15, tf_unavailable=tf_failure)
        hit, report = g.select(c(.44, 100.2), 100.2)
        assert (hit is not None) == tf_failure
        if tf_failure:
            assert report['status'] == 'target_motion_confirmed'


def test_disable_motion_restores_wait_for_the_same_continuous_ramp():
    g = DistanceJumpGuard(motion_enabled=False)
    g.select(c(.2, 100.), 100.)
    g.select(c(.32, 100.1), 100.1)
    hit, report = g.select(c(.44, 100.2), 100.2)
    assert hit is None and report['motion_status'] == 'disabled'


def test_motion_reset_does_not_keep_an_old_anchor():
    g = acquired()
    g.select(c(.32, 100.1), 100.1)
    g.clear()
    hit, report = g.select(c(.8, 101.), 101.)
    assert hit is not None and report['status'] == 'target_acquired'
    assert g.select(c(.92, 101.1), 101.1)[0] is None
    assert g.select(c(1.04, 101.2), 101.2)[1]['status'] == 'target_motion_confirmed'


def test_tf_grace_expiry_also_disqualifies_early_motion_acceptance():
    g = acquired()
    g.select(c(.32, 100.1), 100.1)
    g.select(None, 100.15, tf_unavailable=True)
    # Source/receipt intervals would otherwise pass the motion checks, but the
    # interrupted TF confirmation has already exceeded its separate 0.2s grace.
    hit, report = g.select(c(.44, 100.2), 100.4)
    assert hit is None and report['tf_gap_status'] == 'expired'
    assert report['motion_status'] == 'discontinuous'


@pytest.mark.parametrize('name,value', [('motion_max_gap_s', 0.),
    ('motion_max_speed_mps', -1.), ('motion_tolerance_m', float('nan'))])
def test_invalid_motion_configuration_is_rejected(name, value):
    with pytest.raises(ValueError):
        DistanceJumpGuard(**{name:value})
