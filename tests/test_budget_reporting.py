"""Official agent budget stops must retain their grading outcomes in reports."""

import hashlib
import json

from test_toolkit import TemporaryCase
from gemma_agent.reporting import compare,normalize_result,read_run


class BudgetReportingContracts(TemporaryCase):
    def raw(self,error):
        return {'resolved':False,'duration_seconds':2,'agent_patch':'patch',
            'agent_error':error,'error':error,'grading_error':None,'test_exit_code':1}

    def test_official_limits_are_expected_and_successful_grading_remains_solved(self):
        for error,reason in (('Agent exceeded tool call budget (60 calls)','tool_calls'),
                             ('Agent exceeded turns budget (80 turns)','turns')):
            raw=self.raw(error)
            row=normalize_result(raw,'task')
            self.assertEqual(row['status'],'budget_exhausted')
            self.assertEqual(row['agent_budget_exhaustion'],reason)
            raw.update(resolved=True,test_exit_code=0)
            self.assertEqual(normalize_result(raw,'task')['status'],'solved')

    def test_grading_and_setup_errors_retain_failure_classification(self):
        raw=self.raw('Agent exceeded turns budget (80 turns)')
        raw['grading_error']='Verifier crashed'
        self.assertEqual(normalize_result(raw,'task')['status'],'runtime_error')
        raw.update(grading_error='Environment setup failed',error='Environment setup failed')
        self.assertEqual(normalize_result(raw,'task')['status'],'setup_failure')
        ordinary=self.raw('Unexpected model server disconnect')
        self.assertEqual(normalize_result(ordinary,'task')['status'],'runtime_error')

    def test_legacy_budget_rows_are_read_without_overwriting_raw_artifacts(self):
        metadata={'artifact_kind':'test_fixture','task_ids':['task'],'status':'complete',
            'evaluation':{},'dataset_sha256':'fixture','versions':{},'sandbox':'subprocess',
            'comparison_seed':42,'startup_seconds':1}
        for name in ('A','B'):
            self.write(name+'/run.json',json.dumps(metadata))
            row=normalize_result(self.raw('Agent exceeded turns budget (80 turns)'),'task')
            row['status']='runtime_error'
            self.write(name+'/results.jsonl',json.dumps(row)+'\n')
        path=self.root/'B/results.jsonl'
        original=hashlib.sha256(path.read_bytes()).hexdigest()
        result=compare(self.root/'A',self.root/'B')
        self.assertTrue(result['complete'])
        self.assertEqual(result['infrastructure_failures'],0)
        self.assertEqual(result['candidate_report']['statuses']['budget_exhausted'],1)
        row=read_run(self.root/'B')[1]['task']
        self.assertEqual(row['original_status'],'runtime_error')
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),original)
