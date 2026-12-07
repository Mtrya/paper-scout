"""Q1 probe: how do applicability conditions flow through SnowBall's host
without a VLM in the loop?

Builds a synthetic evidence/case/knowledge library through the OFFICIAL
submission paths (MemoryStore.submit for cases, library.publish_knowledge for
knowledge), then queries it through the real tool entry
(MemorySession.query_experience / experience.reading.read_experience) under
different declared contexts. We audit, field by field, what the host computes
mechanically versus what it leaves to the execution VLM.

Run (CPU, no credentials, no simulator):
    cd code/snowball-probe
    PYTHONPATH=research:research/tests python3 probe_q1_condition_audit.py

Baseline discipline (calibration.md): the fixture mirrors
research/tests/test_manager.py::ManagerTests.setUp and the OfflineIndex
retrieval double; arm A (empty context) is compared against the behavior
asserted by research/tests/test_promotion.py before running the perturbation
arms.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'research'))
sys.path.insert(0, str(REPO / 'research' / 'tests'))

from manager_fixtures import OfflineIndex  # noqa: E402  (repo's own offline retrieval double)
from snowball import library  # noqa: E402
from snowball.experience.reading import read_experience  # noqa: E402
from snowball.memory import MemoryStore  # noqa: E402
from snowball.session import MemorySession  # noqa: E402
from snowball.trace import RunTrace  # noqa: E402

DEPS = {'body': 'b1', 'cameras': 'c1', 'depth': 'd1', 'execution': 'e1',
        'attachment:left': 'g1', 'attachment:right': 'g2'}


def build_world(root: Path):
    """Mirror ManagerTests.setUp: one closed evidence chain + two cases."""
    store = MemoryStore(root / 'memory.sqlite')
    trace = RunTrace(root / 'episode', {})
    session = MemorySession(trace, store, task='lever-press', dependencies=DEPS,
                            retrieval_index=OfflineIndex())
    prior = session.evidence('known_config', {'action_spec': 'Static source',
                                              'coordinate_contract': {'units': 'm'}})
    before = session.evidence('observation', {'state': {}, 'dependencies': dict(DEPS)})
    receipt = session.evidence('receipt', {'before_observation': before['id'],
                                           'executed_actions': 1, 'execution': 'complete',
                                           'dependencies': dict(DEPS)})
    post = session.evidence('observation', {'state': {}, 'dependencies': dict(DEPS),
                                            'after_receipt': receipt['id']})
    sources = {before['id'], receipt['id'], post['id']}

    def case(text, conditions, epistemic='visually_inferred', depends_on=None):
        patch = {'op': 'new', 'local': 'c' + str(abs(hash(text)) % 10000),
                 'kind': 'external', 'module': 'contact_response',
                 'reading_role': 'interaction', 'relation_type': 'observed_interaction',
                 'observed_entity': 'scene_object', 'observable': 'interaction_effect',
                 'text': text, 'conditions': conditions, 'reference_frame': 'world',
                 'epistemic': epistemic, 'evidence': sorted(sources),
                 'receipt_id': receipt['id'], 'post_observation_id': post['id']}
        if depends_on:
            patch['depends_on'] = depends_on
        result = store.submit(patch, allowed_sources=session.allowed,
                              cutoff=session.cutoff, dependencies=DEPS,
                              episode=session.episode)
        assert result['accepted'], result
        return {'id': result['claim_id'], 'revision': result['revision']}

    support = case('A left-arm press with empty closed fingertips displaced the lever; '
                   'the lever stayed down after the gripper cleared.',
                   {'arm': 'left', 'gripper': 'closed', 'support': 'table'})
    support_exec = case('A left-arm press under the recorded execution stack displaced '
                        'the lever; the lever stayed down after the gripper cleared.',
                        {'arm': 'left', 'gripper': 'closed', 'support': 'table'},
                        depends_on=['execution'])
    body_case = store.submit(
        {'op': 'new', 'local': 'cbody', 'kind': 'body', 'module': 'geometry',
         'reading_role': 'intrinsic_candidate', 'observed_entity': 'robot_part',
         'observable': 'relative_geometry',
         'text': 'The held marker tip sits 34 mm beyond the flange along the grasp axis.',
         'conditions': {'grip': 'firm'}, 'reference_frame': 'world',
         'epistemic': 'hypothesis', 'evidence': sorted(sources),
         'depends_on': ['body']},
        allowed_sources=session.allowed, cutoff=session.cutoff, dependencies=DEPS,
        episode=session.episode)
    assert body_case['accepted'], body_case
    counter = case('A left-arm steeply tilted press completed its motion but the lever '
                   'remained high after withdrawal.',
                   {'arm': 'left', 'gripper': 'closed', 'tilt': 'steep'})
    library.organize_archive(store)
    store.annotate_observation(post['id'], DEPS)

    def knowledge(identifier, *, conditions, strength, refs, depends_on=None, text=None,
                  unknowns=None):
        op = {'op': 'add', 'domain': 'external', 'family': 'contact_response',
              'question': 'How should the lever be pressed so displacement persists?',
              'text': text or ('Press with empty closed fingertips and a nearly '
                               'horizontal tool; check the lever again after the '
                               'gripper clears.'),
              'conditions': conditions, 'strength': strength,
              'use': 'Check lever persistence after withdrawal before finishing.',
              'unknowns': unknowns or [], 'refs': refs}
        if depends_on:
            op['depends_on'] = depends_on
        with store.db:
            row = library.publish_knowledge(store, op, allowed={prior['id']},
                                            visible_cases={support['id']: support['revision'],
                                                           counter['id']: counter['revision'],
                                                           support_exec['id']: support_exec['revision']},
                                            visible_knowledge={}, dependencies=DEPS,
                                            frontier=session.source_frontier())
        return row

    k_counter = knowledge('k_counter', conditions={'arm': 'left', 'gripper': 'closed'},
                          strength='observation',
                          refs=[{'type': 'case', 'id': support['id'], 'revision': support['revision'],
                                 'relation': 'support', 'reason': 'Witnessed persistent displacement.'},
                                {'type': 'case', 'id': counter['id'], 'revision': counter['revision'],
                                 'relation': 'counter', 'reason': 'Tilted press left the lever high.'}])
    k_clean = knowledge('k_clean', conditions={'arm': 'left', 'gripper': 'closed'},
                        strength='observation',
                        refs=[{'type': 'case', 'id': support['id'], 'revision': support['revision'],
                               'relation': 'support', 'reason': 'Witnessed persistent displacement.'}])
    k_hyp = knowledge('k_hyp', conditions={'arm': 'left'}, strength='hypothesis',
                      refs=[{'type': 'case', 'id': support['id'], 'revision': support['revision'],
                             'relation': 'support', 'reason': 'Single witness; strength capped.'}])
    k_pin = knowledge('k_pin', conditions={'arm': 'left'}, strength='observation',
                      depends_on=['execution'],
                      refs=[{'type': 'case', 'id': support_exec['id'], 'revision': support_exec['revision'],
                             'relation': 'support', 'reason': 'Witnessed persistent displacement.'}])
    k_fat = knowledge('k_fat', conditions={'arm': 'left'}, strength='observation',
                      refs=[{'type': 'case', 'id': support['id'], 'revision': support['revision'],
                             'relation': 'support', 'reason': 'Witnessed persistent displacement.'}],
                      unknowns=['Filler unknown condition padding for the byte-budget arm. ' + 'x' * 3000])
    k_fat2 = knowledge('k_fat2', conditions={'arm': 'left'}, strength='observation',
                       refs=[{'type': 'case', 'id': support['id'], 'revision': support['revision'],
                              'relation': 'support', 'reason': 'Witnessed persistent displacement.'}],
                       unknowns=['Second filler unknown condition padding. ' + 'y' * 3000])
    return store, session, {'k_counter': k_counter, 'k_clean': k_clean, 'k_hyp': k_hyp,
                            'k_pin': k_pin, 'k_fat': k_fat, 'k_fat2': k_fat2}, support, counter


def card_digest(answer):
    rows = []
    for rank, record in enumerate(answer.get('records', []), start=1):
        applicability = record.get('applicability', {})
        rows.append({
            'delivery_rank': rank,
            'id': record['id'],
            'revision': record['revision'],
            'default_eligible': record.get('default_eligible'),
            'strength': record.get('strength'),
            'conditions': record.get('conditions'),
            'applicability': {k: applicability.get(k) for k in (
                'changed_dependencies', 'unknown_conditions', 'different_conditions',
                'different_descriptions', 'unknown_dependencies')},
            'support_cases': record.get('support_cases'),
            'counter_cases': record.get('counter_cases'),
            'counter_sources': record.get('counter_sources'),
            'source_contested': record.get('source_contested'),
            'source_revised': record.get('source_revised'),
            'retrieval': record.get('retrieval'),
        })
    for nav in answer.get('navigation', []):
        rows.append({'delivery_rank': None, 'id': nav['id'], 'revision': nav['revision'],
                     'navigation_only': True,
                     'exact_read_required': nav.get('exact_read_required', False),
                     'statement_bytes': nav.get('statement_bytes'),
                     'bm_rank': nav.get('bm_rank'), 'dense_rank': nav.get('dense_rank')})
    return {'status': answer.get('status'), 'interpretation': answer.get('interpretation'),
            'selection_policy': answer.get('selection_policy'),
            'omitted_candidates': answer.get('omitted_candidates'),
            'has_continuation': 'candidate_continuation' in answer,
            'cards': rows}


def main() -> None:
    arms = {}
    with tempfile.TemporaryDirectory(prefix='snowball-q1-') as tmp:
        store, session, ks, support, counter = build_world(Path(tmp))

        # ---- Arm A: no declared situation beyond the task -------------------
        session.context.clear(); session.context['task'] = 'lever-press'
        answer = json.loads(session.query_experience(
            {'question': 'How should the lever be pressed so displacement persists?',
             'domain': 'external', 'family': 'contact_response'}))
        arms['A_empty_context'] = card_digest(answer)

        # ---- Arm B: declared situation matches the entries ------------------
        session.context.update({'arm': 'left', 'gripper': 'closed', 'support': 'table'})
        answer = json.loads(session.query_experience(
            {'question': 'How should the lever be pressed so displacement persists?',
             'domain': 'external', 'family': 'contact_response'}))
        arms['B_match'] = card_digest(answer)

        # ---- Arm C: declared arm conflicts (free-text condition) ------------
        session.context['arm'] = 'right'
        answer = json.loads(session.query_experience(
            {'question': 'How should the lever be pressed so displacement persists?',
             'domain': 'external', 'family': 'contact_response'}))
        arms['C_arm_mismatch'] = card_digest(answer)

        # ---- Arm D: planner-rejection scope, explicit opposite-arm premise --
        # Internal host path: the planner refused a right-arm path and the host
        # re-ranks knowledge against the explicit single-arm premise.
        session.context['arm'] = 'right'
        answer, _ = read_experience(session,
                                    'How should the lever be pressed so displacement persists?',
                                    level='knowledge', mode='search',
                                    _planning_no_path_arm='right')
        arms['D_planning_right_arm'] = card_digest(answer)

        # ---- Arm E: changed structural dependency pin (execution hash) ------
        session.context.update({'arm': 'left', 'gripper': 'closed', 'support': 'table'})
        session.dependencies = {**DEPS, 'execution': 'e2-different'}
        answer = json.loads(session.query_experience(
            {'question': 'How should the lever be pressed so displacement persists?',
             'domain': 'external', 'family': 'contact_response'}))
        arms['E_execution_pin_changed'] = card_digest(answer)
        session.dependencies = dict(DEPS)

        # ---- Arm F: byte-budget paging (oversized => navigation handle) -----
        answer = json.loads(session.query_experience(
            {'question': 'How should the lever be pressed so displacement persists?',
             'domain': 'external', 'family': 'contact_response', 'limit': 6}))
        arms['F_default_budget_6000B'] = card_digest(answer)

        # ---- Arm G: case-level read under a conflicting declaration ---------
        answer = json.loads(session.query_experience(
            {'question': 'left arm press lever displaced gripper cleared after withdrawal',
             'level': 'case'}))
        case_rows = []
        for record in answer.get('records', []):
            applicability = record.get('applicability', {})
            case_rows.append({'id': record['id'], 'revision': record.get('revision'),
                              'text': record.get('text', '')[:70],
                              'category': applicability.get('category'),
                              'physical_conditions': applicability.get('physical_conditions'),
                              'body_and_binding': applicability.get('body_and_binding_comparison'),
                              'different_conditions': applicability.get('different_conditions'),
                              'different_descriptions': applicability.get('different_descriptions'),
                              'metric_qualification': applicability.get('metric_qualification'),
                              'current_fact': applicability.get('current_fact'),
                              'geometry_equivalence': applicability.get('geometry_equivalence')})
        arms['G_case_level'] = {'status': answer.get('status'),
                                'interpretation': answer.get('interpretation'),
                                'cards': case_rows}

        # ---- Arm I/J: exact reads of the execution-pinned entry -------------
        pin_id = ks['k_pin']['id']
        session.context.update({'arm': 'left', 'gripper': 'closed', 'support': 'table'})
        session.dependencies = dict(DEPS)
        answer = json.loads(session.query_experience(
            {'level': 'knowledge', 'ids': [pin_id], 'view': 'detail'}))
        record = answer['records'][0]
        arms['I_pin_baseline'] = {
            'id': record['id'], 'default_eligible': record['default_eligible'],
            'applicability': {k: record['applicability'][k] for k in (
                'changed_dependencies', 'unknown_conditions', 'different_descriptions',
                'unknown_dependencies')}}
        session.dependencies = {**DEPS, 'execution': 'e2-different'}
        answer = json.loads(session.query_experience(
            {'level': 'knowledge', 'ids': [pin_id], 'view': 'detail'}))
        record = answer['records'][0]
        arms['J_pin_execution_changed'] = {
            'id': record['id'], 'default_eligible': record['default_eligible'],
            'applicability': {k: record['applicability'][k] for k in (
                'changed_dependencies', 'unknown_conditions', 'different_descriptions',
                'unknown_dependencies')}}
        session.dependencies = dict(DEPS)

        # ---- Arm K: body-pinned case under a changed body identity ----------
        session.dependencies = {**DEPS, 'body': 'b2-different'}
        answer = json.loads(session.query_experience(
            {'question': 'held marker tip flange grasp axis offset', 'level': 'case'}))
        case_rows = []
        for record in answer.get('records', []):
            applicability = record.get('applicability', {})
            case_rows.append({'id': record['id'], 'revision': record.get('revision'),
                              'text': record.get('text', '')[:60],
                              'category': applicability.get('category'),
                              'body_and_binding': applicability.get('body_and_binding_comparison'),
                              'different_conditions': applicability.get('different_conditions'),
                              'metric_qualification': applicability.get('metric_qualification')})
        arms['K_body_pin_changed'] = {'status': answer.get('status'), 'cards': case_rows}
        session.dependencies = dict(DEPS)

        # ---- Arm H: exact-read of one contested knowledge entry -------------
        answer = json.loads(session.query_experience(
            {'level': 'knowledge', 'ids': [ks['k_counter']['id']], 'view': 'detail'}))
        detail = answer['records'][0] if answer.get('records') else {}
        arms['H_exact_detail_counter'] = {
            'id': detail.get('id'), 'default_eligible': detail.get('default_eligible'),
            'counter_cases': detail.get('counter_cases'),
            'counter_sources': detail.get('counter_sources'),
            'source_contested': detail.get('source_contested'),
            'drill_down': detail.get('drill_down')}

        store.close()

    identity = {key: {'id': row['id'], 'revision': row['revision']}
                for key, row in ks.items()}
    print(json.dumps({'knowledge_identity': identity, 'arms': arms}, indent=2, ensure_ascii=False))
    out = Path(__file__).resolve().parent / 'results_q1_condition_audit.json'
    out.write_text(json.dumps({'knowledge_identity': identity, 'arms': arms}, indent=2,
                              ensure_ascii=False))
    print(f'[saved] {out}', file=sys.stderr)


if __name__ == '__main__':
    main()
