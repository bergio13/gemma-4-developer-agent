"""Fresh paired generations under a validated partial-panel environment."""

from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import time

from .config import file_digest,safe_path,validate
from .a31_improvement import SCOPES, SHELLEDIT, validate_candidates
from . import challengers
from .experiments import (candidate_budget,load_experiment,persist_task,write_json)
from .gpu_scope import (budget_check,candidate_models,candidate_order,execution_order,
    load_environment_bundle,load_scope,model_inputs,validate_model_candidates,validate_task_budget_candidates)
from .official import make_evaluator,measured_task,require_versions,start_server,stop_server_verified,validate_official
from .prepared_evaluation import prepared_evaluation
from .review_evaluation import grade_handoff, observe_handoff


async def run_prepared_batch(args):
    from swegemma.models import load_tasks
    from .continuation import ledger_cost
    scope = load_scope(args.scope_policy)
    names=candidate_order(scope)
    model_comparison=scope['scope']=='nine_task_model_comparison'
    budget_pilot=scope['scope']=='task_budget_pilot'
    improvement=scope['scope'] in SCOPES
    shelledit=scope['scope']==SHELLEDIT
    challenger_run = scope['scope'] in challengers.SCOPES
    verify_server=model_comparison or budget_pilot or improvement or challenger_run
    models=candidate_models(scope)
    inputs=model_inputs(scope)
    total=len(names)*len(scope['active_task_ids'])
    bundle = load_environment_bundle(args.environment_bundle,scope)
    environment_root = Path(args.environment_bundle).resolve().parent
    spec = load_experiment(args.experiment)
    stage = spec['stages'][args.stage]
    if (((improvement or scope['scope']==challengers.RETRIEVAL_PILOT)
            and (spec.get('scope')!=scope['scope'] or args.stage!=scope['stage']))
            or stage.get('candidates')!=names or stage.get('task_ids')!=scope['active_task_ids']
            or stage.get('reuse_runs') or stage.get('expected_reused_results')!=0
            or stage.get('expected_new_evaluations')!=total or args.sandbox!='subprocess'
            or args.campaign_allocation_hours!=scope['campaign_allocation_hours'] or args.quota_multiplier!=2):
        raise ValueError('Prepared GPU batch differs from the frozen fresh matrix')
    data_dir,output = Path(args.data_dir),Path(args.output)
    if output.exists():
        raise ValueError('Prepared GPU output is immutable')
    if file_digest(data_dir/'tasks.jsonl')!=scope['dataset_sha256']:
        raise ValueError('GPU task dataset changed')
    from .cpu_regrade_policy import verify_known_blocker
    verify_known_blocker(data_dir,scope)
    versions = require_versions()
    sources = {}
    for name in names:
        source = safe_path(Path(args.experiment).resolve().parent,spec['candidates'][name]['path'])
        info = validate(source)
        if (info['identity']!=scope['candidate_identities'][name]
                or info['evaluation']!=candidate_budget(scope,name)):
            raise ValueError('Frozen candidate identity or budgets differ')
        validate_official(source)
        sources[name] = source
    if model_comparison:
        validate_model_candidates(sources,scope)
    if budget_pilot:
        validate_task_budget_candidates(sources)
    if shelledit:
        validate_candidates(sources)
    from .environment_profiles import canonical_digest
    paths,identities={},{}
    for name in names:
        model_path=Path(args.model_root)/models[name]/'2'
        weights=sorted(model_path.glob('*.safetensors'))
        if not (model_path/'config.json').is_file() or not weights or any(p.stat().st_size<=0 for p in weights):
            raise ValueError('Pinned model v2 input is missing: '+models[name])
        paths[name]=model_path
        identities[name]=canonical_digest({'reference':inputs[name],
            'config_sha256':file_digest(model_path/'config.json'),
            'weight_files':{p.name:p.stat().st_size for p in weights}})
    order=execution_order(scope)
    planning=scope.get('planning_seconds',{})
    startup_estimates={models[name]:planning.get('model_startups',{}).get(name,
        planning.get('model_startup',1200)) for name in names}
    scoped_estimates = budget_pilot or challenger_run
    estimate_keys = {name: name if scoped_estimates else models[name] for name in names}
    task_estimates = (dict(planning['candidate_evaluation_seconds']) if scoped_estimates else
        {model:360 for model in models.values()})
    unstarted=set(models.values())
    switch_remaining=planning.get('model_switch',0) if model_comparison else 0
    def check_budget(pending):
        evaluation_seconds=sum(task_estimates[estimate_keys[name]] for name,task in pending)
        return budget_check(args.budget_ledger,len(pending),
            startup_seconds=sum(startup_estimates[model] for model in unstarted),
            task_seconds=evaluation_seconds/len(pending) if pending else 360,
            setup_seconds=switch_remaining)
    check_budget(order)
    output.mkdir(parents=True)
    shutil.copyfile(args.scope_policy,output/'scope-policy.json')
    shutil.copyfile(args.environment_bundle,output/'environment-bundle.json')
    tasks = {t.instance_id:t for t in load_tasks(data_dir/'tasks.jsonl')}
    profiles = {task:json.loads(safe_path(environment_root,p).read_text())['identity']
        for task,p in bundle['profiles'].items()}
    manifests = {}
    adapter_sha256=file_digest(Path(__file__).with_name('prepared_evaluation.py'))
    for name in names:
        target = output/name
        target.mkdir()
        shutil.copytree(sources[name],target/'candidate')
        manifests[name] = {'artifact_kind':'partial_scope_actual_run','status':'starting',
            'identity':scope['candidate_identities'][name],'model':models[name],'evaluation':candidate_budget(scope,name),
            'dataset_sha256':scope['dataset_sha256'],'versions':versions,'sandbox':'subprocess',
            'comparison_seed':42,'panel':stage.get('panel','partial_initial'),'task_ids':scope['task_ids'],
            'blocked_tasks':{'requests_6757':scope['blocked_evidence']['reason']},
            'scope_policy_identity':scope['identity'],'environment_bundle_identity':bundle['identity'],
            'task_environment_profiles':profiles,'official_validated':True,'contracts_passed':True,
            'model_input_identity':identities[name],
            'preparation_adapter_sha256':adapter_sha256,
            'official_verifier_sha256':scope['official_verifier_sha256'],
            'agent_runner_sha256':scope['agent_runner_sha256'],
            'quota_multiplier':2,'startup_seconds':None,'wall_seconds':None,
            'full_strict_gate_satisfied':False}
        if model_comparison:
            manifests[name].update(comparison_kind='model_size',model_input_reference=inputs[name],
                model_order=scope['model_order'])
        if budget_pilot or shelledit or challenger_run:
            kind = 'task_budget' if budget_pilot else scope['scope']
            manifests[name].update(comparison_kind=kind,model_input_reference=inputs[name])
        if scope.get('not_scheduled_task_ids') or challenger_run:
            manifests[name].update(active_task_ids=scope['active_task_ids'],
                not_scheduled_task_ids=scope.get('not_scheduled_task_ids', []))
        write_json(target/'run.json',manifests[name])
    state = {'artifact_kind':'partial_scope_actual_run','status':'incomplete','expected_generations':total,
        'reused_result_count':0,'execution_order':[],'scope_policy_identity':scope['identity']}
    state['model_servers']=[]
    server = None
    current_model=None
    def stop_active_server():
        nonlocal server
        if server is None:
            return
        record=state['model_servers'][-1]
        active_server = server
        server = None
        if verify_server and getattr(active_server,'log_path',None):
            try:
                path=Path(active_server.log_path)
                with path.open('rb') as stream:
                    stream.seek(max(0,path.stat().st_size-2*1024*1024))
                    content=stream.read(2*1024*1024)
                target=output/'model-servers'/record['candidate']/'server.log'
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(content)
                record['log_file']=target.relative_to(output).as_posix()
            except OSError as error:
                record['log_capture_error']=str(error)
        try:
            if verify_server:
                record['shutdown']=stop_server_verified(active_server)
            else:
                active_server.stop()
                record['shutdown']={'status':'complete','basis':'official server stop'}
        except BaseException as error:
            record['shutdown']={'status':'failed','error':f'{type(error).__name__}: {error}'}
            raise
        finally:
            write_json(output/'batch.json',state)
    try:
        for index,(name,task_id) in enumerate(order):
            if current_model!=models[name]:
                if server is not None:
                    stop_active_server()
                    switch_remaining=0
                check_budget(order[index:])
                write_json(output/'active-task.json',{'status':'model_startup','candidate':name})
                record={'candidate':name,'model':models[name],'status':'starting'}
                state['model_servers'].append(record)
                write_json(output/'batch.json',state)
                startup_started=time.monotonic()
                try:
                    server,registry,adapters,startup=start_server(sources[name],paths[name])
                except BaseException as error:
                    record.update(status='failed',elapsed_seconds=time.monotonic()-startup_started,
                        error=f'{type(error).__name__}: {error}')
                    raise
                record.update(status='started',startup_seconds=startup)
                current_model=models[name]
                unstarted.remove(current_model)
                for condition in names:
                    if models[condition]==current_model:
                        manifests[condition].update(status='running',startup_seconds=startup)
                        write_json(output/condition/'run.json',manifests[condition])
            state['last_budget_check']=check_budget(order[index:])
            write_json(output/'active-task.json',{'status':'running','candidate':name,'task_id':task_id,
                'started_monotonic':time.monotonic()})
            destination = output/name/'official'/f'{index:04d}'
            destination.mkdir(parents=True)
            evaluator = make_evaluator(output/name/'candidate',data_dir,destination,registry,adapters)
            started = time.perf_counter()
            prepared = None
            try:
                task = tasks[task_id]
                profile = safe_path(environment_root, bundle['profiles'][task_id])
                observer = observe_handoff(task) if name == challengers.REVIEW else nullcontext()
                with prepared_evaluation(evaluator,tasks[task_id],
                    profile,destination) as prepared, observer as handoff:
                    raw = await measured_task(evaluator,task,index+1,total)
                if handoff is not None:
                    raw['review'] = await grade_handoff(evaluator,task,data_dir,profile,destination,handoff,raw)
            except Exception as error:
                raw = {'resolved':False,'duration_seconds':time.perf_counter()-started,
                    'agent_patch':'','error':f'Environment setup failure: {type(error).__name__}: {error}'}
            finally:
                evaluator.docker.cleanup_all()
            duration = time.perf_counter()-started
            if raw.get('artifact_kind')!='test_fixture':
                raw['artifact_kind'] = 'partial_scope_actual_run'
            else:
                manifests[name]['artifact_kind'] = 'test_fixture'
            raw.update(scope_policy_identity=scope['identity'],environment_bundle_identity=bundle['identity'],
                environment_profile_identity=profiles[task_id],evaluation_preparation=prepared,
                host_duration_seconds=duration)
            if model_comparison or budget_pilot or shelledit or challenger_run:
                raw.update(model=models[name],model_input_identity=identities[name])
            raw['duration_seconds'] = max(duration,raw.get('duration_seconds') or 0)
            if prepared:
                attempts = prepared.get('agent_attempts',[])+prepared.get('verification',{}).get('attempts',[])
                verification_called = bool(prepared.get('verification',{}).get('attempts'))
                if (not prepared.get('agent_complete') or any(p.get('status')!='complete' for p in attempts)
                        or (verification_called or raw.get('resolved')) and not prepared['verification'].get('complete')):
                    raw.update(resolved=False,error='Environment setup preparation is incomplete')
            else:
                raw.update(resolved=False,error='Environment setup preparation was not recorded')
            row = persist_task(output/name,index,raw,task_id)
            state['execution_order'].append([name,task_id])
            state['completed_generations']=len(state['execution_order'])
            write_json(output/'batch.json',state)
            write_json(output/'active-task.json',{'status':'idle'})
            estimate_key = estimate_keys[name]
            task_estimates[estimate_key]=max(task_estimates[estimate_key],duration)
            state['task_estimates_seconds']=dict(task_estimates)
            print(name,task_id,row['status'],f'{duration:.1f}s',flush=True)
            if row['setup_failure']:
                raise RuntimeError('Environment preparation failed; remaining generations deferred')
            state['last_budget_check']=check_budget(order[index+1:])
        stop_active_server()
        state['status'] = 'complete'
        if any(m['artifact_kind']=='test_fixture' for m in manifests.values()):
            state['artifact_kind']='test_fixture'
    except BaseException as error:
        state['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        try:
            stop_active_server()
        finally:
            ledger = json.loads(Path(args.budget_ledger).read_text())
            scope_cost=ledger_cost(ledger)
            carryover=ledger.get('carryover_charged_hours',0)
            state.update(completed_generations=len(state['execution_order']),
                estimated_scope_charged_hours=scope_cost,prior_attempt_carryover_charged_hours=carryover,
                estimated_session_charged_hours=scope_cost-carryover,
                cost_basis='Elapsed session time plus startup allowance; confirmed account changes are separate')
            write_json(output/'batch.json',state)
            for name in manifests:
                manifests[name]['status'] = state['status']
                if state.get('error'): manifests[name]['error'] = state['error']
                write_json(output/name/'run.json',manifests[name])
            try:
                from .screening import matrix_reports
                matrix_reports(output,names,scope=scope)
            except Exception as error:
                write_json(output/'reporting-warning.json',{'warning':str(error),'raw_artifacts_preserved':True})
    return state
