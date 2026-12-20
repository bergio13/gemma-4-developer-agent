"""Freeze the workflow screen and summarize its completed candidate matrix."""

from itertools import combinations
import json
from pathlib import Path
import shutil

from .config import file_digest,load_yaml,safe_path,validate
from .a31_improvement import SCOPES, SHELLEDIT, recommendation as a31_recommendation
from .experiments import load_experiment,write_json
from .packaging import build
from .preparation import prepare
from .reporting import compare,report


SCREEN_TASKS=['fastapi_15588','httpx_3672','requests_7205','rich_3278']


def freeze_screen_candidates(experiment,prompt,output):
    experiment,output=Path(experiment).resolve(),Path(output).resolve()
    spec=load_experiment(experiment)
    baseline=safe_path(experiment.parent,spec['candidates']['B']['path'])
    helpers=safe_path(experiment.parent,spec['candidates']['D']['path'])
    output.mkdir(parents=True,exist_ok=False)
    c2=output/'C2'
    prepare(baseline,c2,variant='baseline',prompt_file=prompt)
    d2=output/'D2'
    shutil.copytree(c2,d2)
    shutil.rmtree(d2/'skills')
    shutil.copytree(helpers/'skills',d2/'skills')
    base_config=load_yaml(baseline,'agent.yaml')
    new_config=load_yaml(c2,'agent.yaml')
    base_config.pop('instruction')
    new_config.pop('instruction')
    if base_config!=new_config:
        raise ValueError('C2 changed configuration beyond the active instruction')
    def contents(root,exclude):
        return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*')
            if p.is_file() and not exclude(p.relative_to(root))}
    if contents(baseline,lambda p:p.as_posix()=='agent.yaml')!=contents(c2,lambda p:p.as_posix()=='agent.yaml'):
        raise ValueError('C2 changed files beyond the active root configuration')
    if contents(c2,lambda p:p.parts[0]=='skills')!=contents(d2,lambda p:p.parts[0]=='skills'):
        raise ValueError('D2 changed files outside its skill directory')
    identities={name:validate(path)['identity'] for name,path in (('B',baseline),('C2',c2),('D2',d2))}
    for name in ('C2','D2'):
        build(output/name,output/(name+'.zip'))
    receipt={'artifact_kind':'frozen_workflow_screen_candidates','identities':identities,
        'prompt_sha256':file_digest(Path(prompt)),'C2_difference':'active root instruction only',
        'D2_difference':'skill directory only','parent_identity':identities['B'],
        'helper_source_identity':validate(helpers)['identity']}
    write_json(output/'candidates.json',receipt)
    return receipt


def matrix_reports(output,names,*,scope=None):
    """Write incremental reports and a recommendation only for a complete real run."""
    from . import challengers

    output=Path(output)
    reports={name:report(output/name) for name in names}
    comparisons={}
    model_comparison=scope is not None and scope.get('scope')=='nine_task_model_comparison'
    budget_pilot=scope is not None and scope.get('scope')=='task_budget_pilot'
    improvement=scope is not None and scope.get('scope') in SCOPES
    shelledit=improvement and scope['scope']==SHELLEDIT
    challenger_run = scope is not None and scope['scope'] in challengers.SCOPES
    for left,right in combinations(names,2):
        kwargs={'scope_policy':scope} if model_comparison or budget_pilot or shelledit or challenger_run else {}
        value=compare(output/left,output/right,**kwargs)
        comparisons[left+'-vs-'+right]=value
        write_json(output/(left+'-vs-'+right+'.json'),value)
    complete=all(value['complete'] and value['infrastructure_failures']==0 for value in comparisons.values())
    manifests={name:json.loads((output/name/'run.json').read_text()) for name in names}
    actual=all(value.get('artifact_kind')=='partial_scope_actual_run' for value in manifests.values())
    ranking=sorted(names,key=lambda name:(-reports[name]['verified_solves'],reports[name]['task_seconds'],name))
    selected=ranking[0] if complete and actual and ranking[0]!=names[0] else None
    recommendation={'artifact_kind':'screening_recommendation','status':'complete' if complete else 'incomplete',
        'ranking':ranking if complete else None,'recommended_candidate':selected,
        'basis':'Verified solves, then measured evaluation time, then candidate ID.',
        'promotion_eligible':False,'actual_model_run':actual}
    confirmation=scope is not None and scope.get('scope')=='nine_task_confirmation'
    if confirmation or model_comparison:
        challenger='A31' if model_comparison else 'D2'
        if names!=['A',challenger]:
            raise ValueError('Confirmation reporting requires the declared frozen pair')
        if any(manifests[name].get('identity')!=scope['candidate_identities'][name]
                or manifests[name].get('scope_policy_identity')!=scope['identity'] for name in names):
            raise ValueError('Confirmation manifest differs from its frozen candidate or scope')
        gain=reports[challenger]['verified_solves']-reports['A']['verified_solves']
        selected=challenger if complete and actual and gain>0 else None
        recommendation.update(artifact_kind='model_comparison_recommendation' if model_comparison else 'confirmation_recommendation',
            recommended_candidate=selected,net_verified_solve_gain=gain,
            broader_confirmation_recommended=selected is not None,
            scope_policy_identity=scope['identity'],
            basis='Positive net verified-solve gain over fresh A. Runtime is secondary.')
        if model_comparison:
            recommendation.update(model_order=scope['model_order'],
                limitation='One sequential 31B-then-12B comparison can include model-order effects.')
    if budget_pilot:
        value=next(iter(comparisons.values()))
        gain=value['solve_gain'] if complete and actual else None
        projection=value['projected_official_seconds']
        if gain is None:
            decision='incomplete'
        elif gain <= 0:
            decision='retain_four_minutes'
        elif projection is None or projection >= 12*3600:
            decision='review_runtime_before_advancing'
        elif gain == 1:
            decision='repeat_fresh_pairs'
        else:
            decision='confirm_on_holdout'
        selected=names[1] if decision=='confirm_on_holdout' else None
        recommendation.update(artifact_kind='task_budget_pilot_recommendation',decision=decision,
            recommended_candidate=selected,net_verified_solve_gain=gain,projected_official_seconds=projection,
            basis='Two net repairs support holdout confirmation. One supports a fresh repeat. A tie or loss retains four minutes.')
    if improvement:
        if names != scope['candidate_order'] or any(
                manifests[name].get('identity') != scope['candidate_identities'][name]
                or manifests[name].get('scope_policy_identity') != scope['identity'] for name in names):
            raise ValueError('A31 report differs from the frozen scope or candidate identities')
        recommendation = a31_recommendation(scope,reports,comparisons,complete=complete,actual=actual)
    if challenger_run:
        review = challengers.summarize_reviews(output)
        write_json(output/'review-summary.json', review)
        recommendation = challengers.recommendation(
            scope, reports, comparisons, review, complete=complete, actual=actual)
    write_json(output/'recommendation.json',recommendation)
    for name,value in reports.items():
        write_json(output/name/'report.json',value)
    first=next(iter(comparisons.values()))
    write_json(output/'comparison.json',first)
    title='# A versus D2 confirmation' if confirmation else '# Candidate screening comparison'
    if model_comparison:
        title='# A on 12B versus A31 on 31B'
    if budget_pilot:
        title='# A31 at four versus five minutes'
    if shelledit:
        title='# A31 versus A31-ShellEdit'
    lines=[title,'','| Candidate | Completed | Verified repairs | Evaluation seconds |',
        '| --- | --- | --- | --- |']
    for name,value in reports.items():
        lines.append(f"| {name} | {value['completed']}/{value['active_tasks']} | {value['verified_solves']}/{value['active_tasks']} | {value['task_seconds']:.1f} |")
    lines+=['','Each report includes blocked, unscheduled and pending task rows.',
        'Pairwise JSON reports include gains, regressions, runtime projections and trace diagnostics.',
        'The allowance ledger records full-session cost.','']
    if budget_pilot:
        lines.append('Pilot decision: '+recommendation['decision'].replace('_',' ')+'.')
    elif improvement:
        lines += ['Decision: '+recommendation['decision'].replace('_',' ')+'.',
            'Candidate: '+(recommendation['recommended_candidate'] or 'A31')+'.', recommendation['basis']]
    elif challenger_run:
        lines.extend([recommendation['basis'],
                      f"Reviewer activated on {review['activated']} of {review['episodes']} tasks.",
                      f"{review['timely']} handoffs left at least {challengers.MIN_REVIEW_SECONDS} seconds for review.",
                      f"Reviewer rescues {review['rescues']} and regressions {review['regressions']}."])
    else:
        lines+=['Recommended candidate for the next plan is '+(selected or 'undetermined')+'.',
            'Promotion requires later development and holdout evidence.']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'complete':complete,'active_tasks':first['active_tasks'],
        'infrastructure_failures':max(value['infrastructure_failures'] for value in comparisons.values()),
        'recommendation':recommendation}


def combine_model_comparisons(receipt_path, extension_dir, output, scope):
    """Combine verified disjoint task pairs while preserving their source cohorts."""
    from .config import digest
    from .environment_profiles import canonical_digest
    from .gpu_scope import CONFIRMATION_TASKS, MODEL_PILOT_TASKS
    from .reporting import read_run

    receipt=json.loads(Path(receipt_path).read_text())
    if (receipt.get('identity')!=canonical_digest({k:v for k,v in receipt.items() if k!='identity'})
            or receipt.get('artifact_kind')!='verified_actual_model_pilot_receipt'
            or receipt['archive_sha256']!=scope['pilot_archive_sha256']
            or receipt['identity']!=scope['pilot_receipt_identity']
            or receipt['active_task_ids']!=MODEL_PILOT_TASKS):
        raise ValueError('Pilot evidence receipt is incomplete or changed')
    for name,content in receipt['files'].items():
        if digest(content.encode())!=receipt['selected_file_hashes'].get(name):
            raise ValueError('Pilot source artifact differs: '+name)
    if set(scope['active_task_ids'])&set(MODEL_PILOT_TASKS) or (
            set(scope['active_task_ids'])|set(MODEL_PILOT_TASKS)!=set(CONFIRMATION_TASKS)):
        raise ValueError('Pilot and extension tasks must partition the nine-task panel')
    for key in ('dataset_sha256','candidate_identities','candidate_models','model_inputs',
                'official_verifier_sha256','agent_runner_sha256','seed'):
        if receipt['conditions'].get(key)!=scope.get(key):
            raise ValueError('Unmatched pilot conditions: '+key)
    actual_adapter=file_digest(Path(__file__).with_name('prepared_evaluation.py'))
    if receipt['preparation_adapter_sha256']!=actual_adapter:
        raise ValueError('Pilot preparation source differs')

    extension_dir,output=Path(extension_dir),Path(output)
    panels={}
    warnings=[]
    metadata_by_candidate={}
    pilot_metadata_by_candidate={}
    infrastructure=0
    complete=True
    for candidate in ('A','A31'):
        prefix='runs/'+candidate+'/'
        pilot_metadata=json.loads(receipt['files'][prefix+'run.json'])
        pilot_metadata_by_candidate[candidate]=pilot_metadata
        pilot_rows=[json.loads(line) for line in receipt['files'][prefix+'results.jsonl'].splitlines()]
        if (pilot_metadata.get('artifact_kind')!='partial_scope_actual_run'
                or pilot_metadata.get('status')!='complete'
                or pilot_metadata.get('identity')!=scope['candidate_identities'][candidate]
                or len(pilot_rows)!=4 or {row['instance_id'] for row in pilot_rows}!=set(MODEL_PILOT_TASKS)):
            raise ValueError('Pilot candidate results are incomplete or changed')
        if any(row.get('artifact_kind')!='partial_scope_actual_run'
                or type(row.get('resolved')) is not bool for row in pilot_rows):
            raise ValueError('Pilot receipt contains non-actual outcomes')
        metadata,rows,malformed={}, {}, []
        if (extension_dir/candidate/'run.json').exists():
            metadata,rows,malformed=read_run(extension_dir/candidate)
            for key in ('identity','model','evaluation','dataset_sha256','versions','sandbox',
                        'comparison_seed','model_input_identity','model_input_reference'):
                if metadata.get(key)!=pilot_metadata.get(key):
                    raise ValueError('Unmatched model cohort conditions: '+key)
            if (metadata.get('artifact_kind')!='partial_scope_actual_run'
                    or metadata.get('scope_policy_identity')!=scope['identity']
                    or metadata.get('active_task_ids')!=scope['active_task_ids']
                    or metadata.get('preparation_adapter_sha256')!=actual_adapter
                    or metadata.get('official_verifier_sha256')!=scope['official_verifier_sha256']
                    or metadata.get('agent_runner_sha256')!=scope['agent_runner_sha256']):
                raise ValueError('Extension provenance differs from its frozen scope')
            if set(rows)-set(scope['active_task_ids']):
                raise ValueError('Extension repeats a pilot task or contains an unexpected task')
            if any(row.get('artifact_kind')!='partial_scope_actual_run' for row in rows.values()):
                raise ValueError('Extension contains non-actual outcomes')
        metadata_by_candidate[candidate]=metadata
        warnings.extend(str(value) for value in malformed)
        complete=complete and not malformed and metadata.get('status')=='complete' and len(rows)==5
        pilot={row['instance_id']:row for row in pilot_rows}
        panels[candidate]=[]
        for task in scope['task_ids']:
            cohort='pilot' if task in pilot else 'extension'
            row=pilot.get(task) if task in pilot else rows.get(task)
            if task=='requests_6757':
                panels[candidate].append({'instance_id':task,'status':'blocked','resolved':None})
            elif row is None:
                panels[candidate].append({'instance_id':task,'status':'pending','resolved':None,
                    'source_cohort':cohort})
            else:
                panels[candidate].append(dict(row,source_cohort=cohort))
                infrastructure+=int(bool(row.get('setup_failure')) or row.get('status') in
                    ('setup_failure','runtime_error','malformed_result'))
    if all(metadata_by_candidate.values()):
        for key in ('environment_bundle_identity','task_environment_profiles'):
            if metadata_by_candidate['A'].get(key)!=metadata_by_candidate['A31'].get(key):
                raise ValueError('Extension pair has unmatched preparation: '+key)
    maps={name:{row['instance_id']:row for row in rows} for name,rows in panels.items()}
    gains=[task for task in CONFIRMATION_TASKS if maps['A31'][task]['resolved'] is True
        and maps['A'][task]['resolved'] is False]
    regressions=[task for task in CONFIRMATION_TASKS if maps['A31'][task]['resolved'] is False
        and maps['A'][task]['resolved'] is True]
    complete=complete and infrastructure==0
    solves={name:sum(row['resolved'] is True for row in rows) for name,rows in panels.items()}
    selected=None
    if complete:
        selected='A31' if solves['A31']>solves['A'] else 'A'
    timings={}
    for name,rows in panels.items():
        scheduled=[row for row in rows if row['instance_id']!='requests_6757']
        values=[(row.get('phase_timings') or {}).get('competition_task_seconds') for row in scheduled]
        measured=all(type(value) in (int,float) for value in values)
        durations=[row.get('duration_seconds') for row in scheduled]
        known_durations=[value for value in durations if type(value) in (int,float)]
        startups=[pilot_metadata_by_candidate[name].get('startup_seconds'),
            metadata_by_candidate[name].get('startup_seconds')]
        projection=None
        task_count=scope.get('official_task_count_projection_assumption',120)
        if complete and measured and all(type(value) in (int,float) for value in startups):
            projection=max(startups)+task_count*max(values)
        timings[name]={'evaluation_seconds':sum(durations) if len(known_durations)==9 else None,
            'observed_evaluation_seconds':sum(known_durations) if known_durations else None,
            'competition_max_task_seconds':max(values) if measured else None,
            'projection_task_count_assumption':task_count,'competition_runtime_projection_seconds':projection,
            'projection_basis':'Slowest measured startup plus assumed task count times slowest measured setup/agent phase.'}
    result={'artifact_kind':'combined_actual_model_comparison','complete':complete,
        'scope_policy_identity':scope['identity'],'pilot_archive_sha256':receipt['archive_sha256'],
        'pilot_scope_policy_identity':receipt['scope_policy_identity'],'pilot_outcomes':8,
        'extension_outcomes':sum(row.get('source_cohort')=='extension' and type(row['resolved']) is bool
            for rows in panels.values() for row in rows),
        'active_tasks':9,'task_rows':panels,'verified_solves':solves,
        'gains':gains,'regressions':regressions,'net_solve_gain':solves['A31']-solves['A'],
        'extension_verified_solves':{name:sum(row['resolved'] is True and row.get('source_cohort')=='extension'
            for row in rows) for name,rows in panels.items()},'timings':timings,
        'infrastructure_failures':infrastructure,'parsing_warnings':warnings,
        'recommended_candidate':selected,'promotion_eligible':False,
        'limitations':['Two GPU sessions with separate task cohorts','31B runs before 12B',
            'Full pilot traces remain in the preserved original archive',
            'First-edit timings can include repository scratch files']}
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'comparison.json',result)
    write_json(output/'pilot-evidence-receipt.json',receipt)
    lines=['# Combined nine-task model comparison','',
        '| Candidate | Completed | Verified repairs |','| --- | --- | --- |']
    for name,rows in panels.items():
        completed=sum(type(row['resolved']) is bool for row in rows)
        lines.append(f'| {name} | {completed}/9 | {solves[name]}/9 |')
    lines+=['','Requests 6757 is retained as blocked in both ten-row reports.',
        'Pilot outcomes are reused only in this combined report. The extension generates ten fresh outcomes.',
        'Full source-cohort artifacts remain linked by their archive and file hashes.',
        '', 'Recommended candidate for broader validation is '+(selected or 'undetermined')+'.',
        'Production promotion remains pending broader development and holdout evidence.']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result
