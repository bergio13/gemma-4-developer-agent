"""Public certificate evidence and an explicitly ineligible TLS experiment."""

import inspect
import json
from pathlib import Path
import shlex

from .experiments import write_json


NO_CHECK_TIME = 0x200000
OVERLAY = '''import ssl
_original_new = ssl.SSLContext.__new__
def _diagnostic_new(cls, *args, **kwargs):
    context = _original_new(cls, *args, **kwargs)
    context.verify_flags |= 0x200000
    return context
ssl.SSLContext.__new__ = staticmethod(_diagnostic_new)
'''


def snapshot_certificates(workspace):
    """Standalone, read-only probe. Export public certificates and parsing errors."""
    import datetime
    import hashlib
    from pathlib import Path
    import re
    import ssl
    import sys
    import tempfile
    import time

    workspace = Path(workspace).resolve()
    root = workspace/'tests/certs'
    now = time.time()
    evidence = {'utc_time':datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat(),
        'epoch':now, 'python':sys.version, 'openssl':ssl.OPENSSL_VERSION, 'certificates':[], 'errors':[]}
    if not root.is_dir() or root.is_symlink():
        raise ValueError('Official snapshot certificate directory unavailable')
    paths = sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.pem','.crt'))
    if len(paths) > 64:
        raise ValueError('Certificate evidence exceeds the bounded file count')
    for path in paths:
        row = {'path':path.relative_to(workspace).as_posix()}
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('Certificate path escapes snapshot')
            if not path.is_file() or path.stat().st_size > 16384:
                raise ValueError('Oversized or non-regular certificate')
            data = path.read_bytes()
            row['sha256'] = hashlib.sha256(data).hexdigest()
            blocks = re.findall(rb'-----BEGIN CERTIFICATE-----\s*[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----',data)
            if not 1<=len(blocks)<=8 or len(blocks)!=data.count(b'-----BEGIN CERTIFICATE-----'):
                raise ValueError('Expected one to eight well-formed public certificate blocks')
            public_blocks = [block.decode('ascii').replace('\r\n','\n')+'\n' for block in blocks]
            chain = []
            # Parse every public block in order. Keys and surrounding file text
            # stay outside the parser's temporary file and the exported PEM.
            with tempfile.TemporaryDirectory(prefix='gemma-public-cert-') as temporary:
                public = Path(temporary)/'certificate.pem'
                for index,pem in enumerate(public_blocks):
                    public.write_text(pem,encoding='ascii')
                    parsed = ssl._ssl._test_decode_cert(str(public))
                    before = ssl.cert_time_to_seconds(parsed['notBefore'])
                    after = ssl.cert_time_to_seconds(parsed['notAfter'])
                    chain.append({'index':index,'pem_sha256':hashlib.sha256(pem.encode('ascii')).hexdigest(),
                        'der_sha256':hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest(),
                        'not_before':parsed['notBefore'],'not_after':parsed['notAfter'],
                        'expired':now>after,'not_yet_valid':now<before,
                        'subject':parsed.get('subject'),'issuer':parsed.get('issuer')})
            pem = ''.join(public_blocks)
            row.update(public_pem=pem,public_pem_sha256=hashlib.sha256(pem.encode('ascii')).hexdigest(),
                contains_private_key_material=b'PRIVATE KEY' in data,
                certificate_count=len(chain),certificate_chain=chain)
            # Existing callers use the first certificate's fields for the leaf.
            row.update({key:chain[0][key] for key in
                ('der_sha256','not_before','not_after','expired','not_yet_valid','subject','issuer')})
        except (ValueError, OSError, UnicodeError, KeyError, ssl.SSLError) as error:
            row['error'] = f'{type(error).__name__}: {error}'[:1000]
            evidence['errors'].append(row['path'])
        evidence['certificates'].append(row)
    return evidence


def install_overlay(venv, source):
    """Install only in the fresh exploratory environment, with idempotent guards."""
    import hashlib
    import os
    from pathlib import Path
    import ssl
    import sys
    import sysconfig
    import tempfile

    venv = Path(venv).resolve()
    site = Path(sysconfig.get_path('purelib')).resolve()
    if Path(sys.prefix).resolve() != venv or not site.is_relative_to(venv):
        raise ValueError('Certificate overlay requires the isolated task interpreter')
    files = {'gemma_certificate_time_experiment.py':source,
        'gemma_certificate_time_experiment.pth':'import gemma_certificate_time_experiment\n'}
    for name, content in files.items():
        target = site/name
        if target.is_symlink() or (target.exists() and target.read_text(encoding='utf-8') != content):
            raise ValueError('Conflicting certificate overlay file')
        descriptor, temporary = tempfile.mkstemp(prefix='.tls-experiment-',dir=site)
        try:
            with os.fdopen(descriptor,'w',encoding='utf-8',newline='\n') as stream:
                stream.write(content)
            os.replace(temporary,target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return {'source_sha256':hashlib.sha256(source.encode()).hexdigest(), 'source':source,
        'pth_sha256':hashlib.sha256(files['gemma_certificate_time_experiment.pth'].encode()).hexdigest(),
        'site':str(site), 'previous_verify_flags':int(ssl.create_default_context().verify_flags),
        'certificate_time_policy':'ignore_validity_period',
        'health_gate_eligible':False, 'promotion_eligible':False}


def synthetic_tls_checks(exploratory):
    """Check actual loopback handshakes using generated certificates outside the repo."""
    import datetime
    from pathlib import Path
    import socket
    import ssl
    import tempfile
    import threading
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    key = rsa.generate_private_key(public_exponent=65537,key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'Diagnostic CA')])
    ca = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number()).not_valid_before(now-datetime.timedelta(days=10))
        .not_valid_after(now+datetime.timedelta(days=10))
        .add_extension(x509.BasicConstraints(ca=True,path_length=None),critical=True)
        .add_extension(x509.KeyUsage(True,False,False,False,False,True,True,False,False),critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()),critical=False)
        .sign(key,hashes.SHA256()))
    leaf_key = rsa.generate_private_key(public_exponent=65537,key_size=2048)
    def leaf(expired):
        return (x509.CertificateBuilder().subject_name(x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME,'localhost')])).issuer_name(name)
            .public_key(leaf_key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now-datetime.timedelta(days=2))
            .not_valid_after(now+datetime.timedelta(days=-1 if expired else 1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName('localhost')]),critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()),critical=False)
            .sign(key,hashes.SHA256()))
    rows = []
    with tempfile.TemporaryDirectory(prefix='gemma-tls-probe-') as temporary:
        directory = Path(temporary)
        cert = directory/'server.pem'
        private = directory/'server.key'
        private.write_bytes(leaf_key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        for case, expired, trusted, hostname in [('expired',True,True,'localhost'),
                ('untrusted',False,False,'localhost'),('hostname',False,True,'wrong.invalid')]:
            cert.write_bytes(leaf(expired).public_bytes(serialization.Encoding.PEM))
            server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_context.load_cert_chain(cert,private)
            client_context = ssl.create_default_context()
            if trusted:
                client_context.load_verify_locations(cadata=ca.public_bytes(serialization.Encoding.PEM).decode())
            if bool(client_context.verify_flags & 0x200000) != exploratory:
                raise ValueError('Effective TLS verification flags do not match the diagnostic condition')
            server_errors = []
            with socket.socket() as listener:
                listener.bind(('127.0.0.1',0))
                listener.listen(1)
                listener.settimeout(3)
                def serve():
                    try:
                        connection,_ = listener.accept()
                        with connection:
                            connection.settimeout(3)
                            with server_context.wrap_socket(connection,server_side=True) as secured:
                                secured.recv(1)
                    except (OSError, ssl.SSLError) as error:
                        server_errors.append(str(error)[:500])
                thread = threading.Thread(target=serve,daemon=True)
                thread.start()
                row = {'case':case,'verify_flags':int(client_context.verify_flags), 'accepted':False}
                try:
                    with socket.create_connection(listener.getsockname(),timeout=3) as raw:
                        with client_context.wrap_socket(raw,server_hostname=hostname) as secured:
                            secured.sendall(b'x')
                            row['accepted'] = True
                except ssl.SSLCertVerificationError as error:
                    row.update(verification_code=error.verify_code,error=str(error)[:1000])
                finally:
                    thread.join(4)
                if thread.is_alive():
                    raise TimeoutError('Synthetic TLS server did not terminate')
                row['server_errors'] = server_errors
                rows.append(row)
    expected_codes = {'expired':{10},'untrusted':{18,19,20,21},'hostname':{62}}
    passed = all(r['accepted'] if r['case']=='expired' and exploratory else
        not r['accepted'] and r.get('verification_code') in expected_codes[r['case']] for r in rows)
    return {'artifact_kind':'test_fixture','passed':passed,'cases':rows,
        'certificate_time_policy':'ignore_validity_period' if exploratory else 'strict',
        'health_gate_eligible':not exploratory,'promotion_eligible':not exploratory}


def run_probe(manager, sandbox_id, function, arguments, destination, label, timeout=20):
    code = 'import json; '+f'exec({inspect.getsource(function)!r}); print(json.dumps({function.__name__}(*{arguments!r})))'
    try:
        result = manager.exec(sandbox_id,'cd /workspace && python3 -s -c '+shlex.quote(code),timeout=timeout)
    except Exception as error:
        write_json(Path(destination)/(label+'-transport.json'),
            {'status':'failed','timeout_seconds':timeout,'error':f'{type(error).__name__}: {error}'[:2000]})
        raise
    record = {'exit_code':result.exit_code,'stdout':(result.stdout or '')[-1500000:],
        'stderr':(result.stderr or '')[-12000:]}
    write_json(Path(destination)/(label+'-transport.json'),record)
    if result.exit_code != 0 or len(result.stdout or '') > 1500000:
        raise ValueError(f'Certificate probe failed or exceeded bounds: {label}')
    try:
        data = json.loads(result.stdout)
        if not isinstance(data,dict):
            raise ValueError('Expected a probe object')
    except (ValueError,TypeError) as error:
        raise ValueError(f'Malformed certificate probe: {label}') from error
    write_json(Path(destination)/(label+'.json'),data)
    return data


def verification_probe(exploratory):
    def probe(manager,sandbox_id,destination):
        record = {'certificate_time_policy':'ignore_validity_period' if exploratory else 'strict',
            'health_gate_eligible':not exploratory,'promotion_eligible':not exploratory}
        if exploratory:
            record['overlay'] = run_probe(manager,sandbox_id,install_overlay,
                (str(manager.sandboxes[sandbox_id]['venv']),OVERLAY),destination,'certificate-overlay',15)
        record['synthetic_tls'] = run_probe(manager,sandbox_id,synthetic_tls_checks,
            (exploratory,),destination,'synthetic-tls',30)
        if not record['synthetic_tls'].get('passed'):
            raise ValueError('Synthetic TLS checks failed. Control execution blocked')
        return record
    return probe


async def capture_snapshot_certificates(agent_dir,data_dir,output):
    import asyncio
    from .config import file_digest
    from .official import make_evaluator, require_versions
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness import container_setup as setup
    from swegemma.models import load_tasks
    from swegemma.sandbox import sandbox_start, sandbox_stop

    data_dir,output = Path(data_dir),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    task = next(t for t in load_tasks(data_dir/'tasks.jsonl') if t.instance_id=='requests_6757')
    paths = resolve_task_snapshot_paths(data_dir/'snapshots',task.instance_id,task.repo)
    evaluator = make_evaluator(agent_dir,data_dir,output,{},None)
    manager,sandbox_id = evaluator.docker,None
    record = {'artifact_kind':'public_certificate_evidence','status':'incomplete','versions':require_versions(),
        'dataset_sha256':file_digest(data_dir/'tasks.jsonl'),'repo':task.repo,'base_commit':task.base_commit,
        'snapshot_identities':[file_digest(p) if p else None for p in paths], 'cleanup_complete':False}
    try:
        sandbox_id = await sandbox_start(manager)
        await asyncio.to_thread(setup.setup_container_wheels,manager,sandbox_id,evaluator.config)
        await asyncio.to_thread(setup.extract_snapshot,manager,sandbox_id,paths[0],
            base_snapshot_path=paths[1],patch_path=paths[2])
        record['evidence'] = run_probe(manager,sandbox_id,snapshot_certificates,
            (str(manager.sandboxes[sandbox_id]['workspace']),),output,'snapshot-certificates',15)
        record['status'] = 'complete' if not record['evidence']['errors'] else 'partial'
    except Exception as error:
        record.update(status='failed',error=f'{type(error).__name__}: {error}'[:3000])
    finally:
        try:
            if sandbox_id is not None:
                await sandbox_stop(manager,sandbox_id)
        finally:
            manager.cleanup_all()
            record['cleanup_complete'] = True
            write_json(output/'certificate-evidence.json',record)
    return record


def validate_certificate_capture(record,inputs):
    """Check the fresh capture against the preserved snapshot and public evidence."""
    from .requests_diagnostic import certificate_comparison

    if not record or record.get('status')!='complete' or record.get('cleanup_complete') is not True:
        raise ValueError('Certificate capture is incomplete or cleanup is unverified')
    if (record.get('dataset_sha256')!=inputs['dataset_sha256']
            or record.get('snapshot_identities')!=inputs['snapshot_identities']
            or record.get('base_commit')!=inputs['base_commit'] or record.get('repo')!=inputs['repo']):
        raise ValueError('Fresh certificate snapshot differs from the preserved diagnostic')
    evidence = record.get('evidence',{})
    rows = evidence.get('certificates',[])
    paths = [r['path'] for r in rows]
    if (evidence.get('errors') or len(paths)!=len(set(paths))
            or not set(inputs['required_paths']).issubset(paths)):
        raise ValueError('Required client, server or CA certificate evidence is missing')
    for row in rows:
        if any(not row.get(key) for key in ('sha256','der_sha256','public_pem','not_before','not_after')):
            raise ValueError('Certificate hashes or validity evidence are incomplete')
        if 'PRIVATE KEY' in row['public_pem']:
            raise ValueError('Public certificate evidence contains a private-key block')
    return certificate_comparison(record,inputs['upstream_certificates'])


def write_certificate_report(output,result):
    """Export evidence completeness separately from the strict grading gate."""
    output = Path(output)
    record = result.get('certificate_capture',{})
    comparison = result.get('certificate_comparison')
    write_json(output/'certificate-comparison.json',{
        'artifact_kind':'public_certificate_comparison','status':result['status'],
        'capture_status':record.get('status','unknown'),'comparison':comparison,
        'error':result.get('error'),'health_gate_eligible':False,'promotion_eligible':False})
    rows = (record.get('evidence') or {}).get('certificates',[])
    lines = ['# Requests 6757 certificate evidence','',
        f"Capture workflow status {result['status']}. Certificate capture status {record.get('status','unknown')}.",
        'The strict ten-task gate still requires an organizer-supported certificate remedy.', '',
        '| Snapshot path | Valid from | Valid until | Expired | Original file SHA-256 |',
        '| --- | --- | --- | --- | --- |']
    lines.extend(f"| {r['path']} | {r.get('not_before','unknown')} | {r.get('not_after','unknown')} | "
        f"{r.get('expired','unknown')} | {r.get('sha256','unknown')} |" for r in rows)
    if result.get('error'):
        lines += ['',result['error']]
    lines += ['', '## Previously inspected upstream files','',
        '| Path | Exact file hash match |','| --- | --- |']
    lines.extend(f"| {r['path']} | {r['matches'] if r['matches'] is not None else 'unknown'} |"
        for r in (comparison or {}).get('upstream_comparison',[]))
    evidence = record.get('evidence') or {}
    lines += ['',f"Capture time {evidence.get('utc_time','unknown')}.",
        f"Python {evidence.get('python','unknown')}.",f"OpenSSL {evidence.get('openssl','unknown')}.",
        '', 'The original-file hash includes the complete source file. Exported PEM content contains public certificates.',
        'Completed strict and exploratory grading controls are preserved in the earlier diagnostic export.',
        'Exploratory controls retain false health-gate and promotion eligibility.', '']
    (output/'certificate-evidence-report.md').write_text('\n'.join(lines),encoding='utf-8')
    draft = ['# Organizer certificate-fixture request draft','',
        'Requests 6757 strict reference grading fails test_different_connection_pool_for_mtls_settings',
        'with SSLV3_ALERT_CERTIFICATE_EXPIRED. The matched strict run reports 326 passed and one failed test.',
        'A separate NO_CHECK_TIME experiment reports 327 passed tests. Both have one skip and one xfail.',
        'The exploratory records have false health-gate and promotion eligibility.',
        'Synthetic probes retain untrusted-issuer and hostname rejection while demonstrating the expiry effect.',
        'Please provide an official fixture remedy or supported preparation policy for strict calibration.', '',
        *lines,'']
    (output/'organizer-diagnostic-draft.md').write_text('\n'.join(draft),encoding='utf-8')
