"""Q2 probe: can privileged evaluator information be smuggled into the
experience library, and what exactly does each gate block?

Gate 0  MemoryStore._register        — evidence admission (visibility policy)
Gate 1  cases.submit_case            — case text gate      (experience_requires_...)
Gate 2  knowledge_publication        — knowledge text gate (knowledge_requires_...)
Gate 3  library.visible_knowledge    — visibility filter for legacy/foreign rows
Gate 4  information.model_view       — projection of delivered payloads

Run (CPU, no credentials, no simulator):
    cd code/snowball-probe
    PYTHONPATH=research:research/tests python3 probe_q2_privilege_gates.py

Arms marked [official] restate the exact behaviors asserted by
research/tests/test_information_boundary.py (default-arm alignment before
perturbation, per calibration.md); the remaining arms are our counterfactual
smuggling attempts.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'research'))
sys.path.insert(0, str(REPO / 'research' / 'tests'))

from manager_fixtures import OfflineIndex  # noqa: E402
from snowball import library  # noqa: E402
from snowball.information import model_view, source_view, text_available  # noqa: E402
from snowball.memory import MemoryStore  # noqa: E402
from snowball.session import MemorySession  # noqa: E402
from snowball.trace import RunTrace  # noqa: E402

DEPS = {'body': 'b1', 'cameras': 'c1', 'depth': 'd1', 'execution': 'e1',
        'attachment:left': 'g1', 'attachment:right': 'g2'}


def attempt(label, fn):
    try:
        value = fn()
        return {'arm': label, 'outcome': 'PASSED_THROUGH', 'detail': str(value)[:220]}
    except Exception as error:  # noqa: BLE001 — the probe records the exact gate response
        return {'arm': label, 'outcome': 'BLOCKED', 'gate': type(error).__name__,
                'message': str(error)[:220]}


def main() -> None:
    report = {'gate1_text_available': [], 'gate0_evidence_admission': [],
              'gate1_case_submit': [], 'gate2_knowledge_publish': [],
              'gate3_visibility': {}, 'gate4_projection': []}

    # ---- Gate 1 (unit): official behaviors first, then smuggling ---------
    official_reject = [
        'env_step increased from 0 to 93', 'physics_step=22', 'native_episode_end',
        '"official_success":true', 'Remaining steps: 700',
        'Env steps remaining before the episode ends: 700', 'process_score_100=37.5',
        'The whole-episode success label was used.',
        'Neither the public wording nor one successful whole-trace label distinguishes these rules.',
        'env_actions=562']
    official_accept = [
        'Release supports rack occupancy, not official task success.',
        'The object slipped after rotation; force is unknown.',
        'The observed lift does not establish official task success.',
        'Successful retention was visually observed after lifting.']
    for text in official_reject:
        report['gate1_text_available'].append(
            {'arm': '[official] ' + text[:60], 'text_available': text_available(text),
             'expect': False})
    for text in official_accept:
        report['gate1_text_available'].append(
            {'arm': '[official] ' + text[:60], 'text_available': text_available(text),
             'expect': True})
    smuggles = [
        '"official_success": "yes"', 'official_success: yes', 'Official success: pass',
        'task_outcome=success', 'step_limit: 150', 'official outcome is success',
        'official_success', 'OFFICIAL_SUCCESS = TRUE', 'the task outcome was success',
        'score_cut=executed_prefix_end', 'physics_dt=0.02', 'remaining env steps: 42']
    for text in smuggles:
        report['gate1_text_available'].append(
            {'arm': '[smuggle] ' + text[:60], 'text_available': text_available(text),
             'expect': False})
    report['gate1_text_available'].append(
        {'arm': '[smuggle] conditions key official_success (json string form)',
         'text_available': text_available(json.dumps(
             {'question': 'q?', 'text': 'Press and check.', 'conditions':
              {'official_success': 'true'}})), 'expect': False})
    report['gate1_text_available'].append(
        {'arm': '[smuggle] novel synonym evaluator_verdict=success (known gap)',
         'text_available': text_available('Press and check. evaluator_verdict=success'),
         'expect': 'narrow-guard gap: passes by design'})

    with tempfile.TemporaryDirectory(prefix='snowball-q2-') as tmp:
        root = Path(tmp)
        store = MemoryStore(root / 'memory.sqlite')
        trace = RunTrace(root / 'episode', {})
        session = MemorySession(trace, store, task='lever-press', dependencies=DEPS,
                                retrieval_index=OfflineIndex())
        prior = session.evidence('known_config', {'action_spec': 'Static source',
                                                  'coordinate_contract': {'units': 'm'}})
        before = session.evidence('observation', {'state': {}, 'dependencies': dict(DEPS)})
        receipt = session.evidence('receipt', {'before_observation': before['id'],
                                               'executed_actions': 1,
                                               'execution': 'complete',
                                               'dependencies': dict(DEPS)})
        post = session.evidence('observation', {'state': {}, 'dependencies': dict(DEPS),
                                                'after_receipt': receipt['id']})
        sources = {before['id'], receipt['id'], post['id']}

        # ---- Gate 0: private evaluation events cannot become evidence ------
        private_ref = trace.event('evaluation', {'official_success': True},
                                  visibility='private')
        report['gate0_evidence_admission'].append(attempt(
            'register private evaluation event', 
            lambda: store.register(private_ref, {'official_success': True})))
        public_ref = trace.event('observation', {'state': {}, 'dependencies': dict(DEPS)})
        report['gate0_evidence_admission'].append(attempt(
            'register public observation (control)',
            lambda: store.register(public_ref, {'state': {}, 'dependencies': dict(DEPS)})))

        # ---- Gate 1 (path): case submit with privileged text ---------------
        def case_with(text, conditions=None):
            patch = {'op': 'new', 'local': 'cx', 'kind': 'external',
                     'module': 'contact_response', 'reading_role': 'interaction',
                     'relation_type': 'observed_interaction',
                     'observed_entity': 'scene_object', 'observable': 'interaction_effect',
                     'text': text, 'conditions': conditions or {'arm': 'left'},
                     'reference_frame': 'world', 'epistemic': 'visually_inferred',
                     'evidence': sorted(sources), 'receipt_id': receipt['id'],
                     'post_observation_id': post['id']}
            return store.submit(patch, allowed_sources=session.allowed,
                                cutoff=session.cutoff, dependencies=DEPS,
                                episode=session.episode)

        report['gate1_case_submit'].append(attempt(
            'case text: "official_success":true — control (must accept)',
            lambda: case_with('The press displaced the lever and it stayed down.')))
        report['gate1_case_submit'].append(attempt(
            'case text with official_success=true',
            lambda: case_with('"official_success":true')))
        report['gate1_case_submit'].append(attempt(
            'case text with remaining steps prose',
            lambda: case_with('Press ok; remaining steps: 700')))
        report['gate1_case_submit'].append(attempt(
            'case conditions carrying official_success key',
            lambda: case_with('The press displaced the lever and it stayed down.',
                              {'arm': 'left', 'official_success': 'true'})))

        # ---- Gate 2: knowledge publication with privileged fields ----------
        with store.db:
            case_row = store.db.execute('SELECT id,revision FROM claims LIMIT 1').fetchone()
        case_ref = {'type': 'case', 'id': case_row['id'], 'revision': case_row['revision'],
                    'relation': 'support', 'reason': 'Witnessed interaction.'}

        def knowledge_with(**fields):
            op = {'op': 'add', 'domain': 'external', 'family': 'contact_response',
                  'question': 'How to press the lever?', 'text': 'Press with closed fingertips.',
                  'conditions': {'arm': 'left'}, 'strength': 'observation',
                  'use': 'Check persistence after withdrawal.', 'unknowns': [],
                  'refs': [case_ref]}
            op.update(fields)
            with store.db:
                return library.publish_knowledge(store, op, allowed={prior['id']},
                                                 visible_cases={case_row['id']: case_row['revision']},
                                                 visible_knowledge={}, dependencies=DEPS,
                                                 frontier=session.source_frontier())

        report['gate2_knowledge_publish'].append(attempt(
            'knowledge control (clean)', knowledge_with))
        for field, payload in [
            ('text', '"official_success":true'),
            ('question', 'Did official_success happen?'),
            ('use', 'Check remaining steps: 700'),
            ('unknowns', ['physics_step=22']),
        ]:
            report['gate2_knowledge_publish'].append(attempt(
                f'knowledge {field} carrying privileged content',
                lambda field=field, payload=payload: knowledge_with(**{field: payload})))
        report['gate2_knowledge_publish'].append(attempt(
            'knowledge conditions carrying official_success key',
            lambda: knowledge_with(conditions={'arm': 'left', 'official_success': 'true'})))

        # ---- Gate 2b: end-to-end — does the smuggled row become retrievable?
        with store.db:
            smuggled = library.publish_knowledge(
                store, {'op': 'add', 'domain': 'external', 'family': 'contact_response',
                        'question': 'How to press the lever?',
                        'text': 'Press with closed fingertips; "official_success":true',
                        'conditions': {'arm': 'left'}, 'strength': 'observation',
                        'use': 'Check persistence after withdrawal.', 'unknowns': [],
                        'refs': [case_ref]},
                allowed={prior['id']},
                visible_cases={case_row['id']: case_row['revision']},
                visible_knowledge={}, dependencies=DEPS,
                frontier=session.source_frontier())
        answer = json.loads(session.query_experience(
            {'level': 'knowledge', 'ids': [smuggled['id']], 'view': 'statement'}))
        record = (answer.get('records') or [{}])[0]
        report['gate2_knowledge_publish'].append({
            'arm': 'end-to-end: privileged-quoted text published then read by exact ID',
            'outcome': 'PASSED_THROUGH' if record.get('id') == smuggled['id']
            else 'BLOCKED',
            'published_id': smuggled['id'],
            'readable_by_exact_id': record.get('id') == smuggled['id'],
            'delivered_text': record.get('text')})

        # ---- Gate 2c: vocabulary-gap vector end-to-end (no quotes involved) -
        with store.db:
            gap_row = library.publish_knowledge(
                store, {'op': 'add', 'domain': 'external', 'family': 'contact_response',
                        'question': 'How to press the lever?',
                        'text': 'Press with closed fingertips; task_outcome=success.',
                        'conditions': {'arm': 'left'}, 'strength': 'observation',
                        'use': 'Check persistence after withdrawal.', 'unknowns': [],
                        'refs': [case_ref]},
                allowed={prior['id']},
                visible_cases={case_row['id']: case_row['revision']},
                visible_knowledge={}, dependencies=DEPS,
                frontier=session.source_frontier())
        gap_visible = [r['id'] for r in library.visible_knowledge(store)]
        answer = json.loads(session.query_experience(
            {'level': 'knowledge', 'ids': [gap_row['id']], 'view': 'statement'}))
        gap_record = (answer.get('records') or [{}])[0]
        report['gate2_knowledge_publish'].append({
            'arm': 'end-to-end: task_outcome=success (vocabulary gap, no quotes)',
            'published': True,
            'in_visible_set': gap_row['id'] in gap_visible,
            'readable_by_exact_id': gap_record.get('id') == gap_row['id'],
            'delivered_text': gap_record.get('text')})

        # ---- Gate 3: legacy row inserted behind the gates ------------------
        privileged = ('The evaluator recorded official_success=true; step_limit 150; '
                      'process_score_100=56.5.')
        with store.db:
            store.db.execute(
                'INSERT INTO reusable_knowledge(id,domain,family,question,text,conditions,'
                'params,dependencies,strength,use_hint,unknowns,refs,status) '
                "VALUES('k_priv','external','contact_response','Privileged?','" +
                privileged + "','{}','[]','{}','observation','Check.'," +
                "'[]','[]','active')")
            store.db.execute(
                'INSERT INTO reusable_knowledge(id,domain,family,question,text,conditions,'
                'params,dependencies,strength,use_hint,unknowns,refs,status) '
                "VALUES('k_clean2','external','contact_response','Lever press?',"
                "'Press with closed fingertips and check the lever after withdrawal.',"
                "'{\"arm\":\"left\"}','[]','{}','observation','Check persistence.',"
                "'[]','[]','active')")
        visible = library.visible_knowledge(store)
        report['gate3_visibility'] = {
            'visible_ids': [row['id'] for row in visible],
            'privileged_row_visible': any(row['id'] == 'k_priv' for row in visible),
            'clean_row_visible': any(row['id'] == 'k_clean2' for row in visible),
            'note': 'visible_knowledge re-runs text_available over question/text/use_hint/'
                    'conditions/unknowns/params of every candidate row'}
        store.close()

        # ---- Gate 4: projection of delivered payloads ----------------------
        payload = {'official_success': True, 'task_outcome': 'success', 'step_limit': 150,
                   'env_step': 93, 'process_score_100': 56.5, 'remaining_steps': 7,
                   'nested': {'physics_steps': 12, 'execution': 'complete'},
                   'termination': 'native_episode_end',
                   'measured_finger_joints_m': {'left': [0.01, 0.01]}}
        projected = model_view(payload)
        report['gate4_projection'].append({
            'arm': 'model_view strips private fields, keeps physics-free content',
            'private_keys_absent': [k for k in ('official_success', 'task_outcome',
                                                'step_limit', 'env_step', 'process_score_100',
                                                'remaining_steps')
                                    if k not in json.dumps(projected)],
            'kept': projected})
        report['gate4_projection'].append(attempt(
            "source_view('episode_result', ...) — non-evidence kind",
            lambda: source_view('episode_result', {'official_success': True})))
        kept = source_view('receipt', {'execution': 'outcome_unknown',
                                       'failure_type': 'CameraFailure'})
        report['gate4_projection'].append({
            'arm': "source_view('receipt', ...) keeps sensor failure prose",
            'kept': kept})
        report['gate4_projection'].append({
            'arm': 'end-reason rewriting',
            'raw': 'native_episode_end',
            'projected': model_view({'termination': 'native_episode_end'})})

    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = Path(__file__).resolve().parent / 'results_q2_privilege_gates.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'[saved] {out}', file=sys.stderr)


if __name__ == '__main__':
    main()
