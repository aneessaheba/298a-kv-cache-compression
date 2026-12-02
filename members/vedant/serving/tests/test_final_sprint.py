"""CPU checks of the requested gates and unpack-once behavior; no GPU results fabricated."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from test_serving_audit import tiny,Pipe,row
import engine,common,checks


@pytest.mark.parametrize('bits',[2,4,16])
def test_once_predictions_memory_and_calls_match_repeated_unpack(bits):
    pipe=Pipe(tiny().to(torch.bfloat16))
    with engine.OverheadProbe('cpu') as old_probe:
        old=engine.trial(pipe,None,'doc','q','',5,pack_bits=bits,probe=old_probe)
    with engine.OverheadProbe('cpu') as hold_probe:
        held=engine.trial(pipe,None,'doc','q','',5,pack_bits=bits,hold_unpacked=True,probe=hold_probe)
    assert old['prediction']==held['prediction']
    assert old['unpacked_bytes']==old['unpacked_bytes_observed']==0
    assert held['unpacked_bytes']==held['unpacked_bytes_observed']>0
    assert held['document_resident_bytes']==old['document_resident_bytes']
    assert old_probe.summary()['decode.packed_unpack']['calls']==10
    assert hold_probe.summary()['decode.packed_unpack']['calls']==2


def test_awake_copy_released_and_identical_on_second_question():
    pipe=Pipe(tiny());ids=pipe.preprocess('x')
    cache,length=engine.serve.prefill(pipe,None,ids['context_ids'])
    stats=engine.serve.pack_cache(pipe.model,cache,bits=4,hold_unpacked=True)
    first,timing=engine.answer(pipe,cache,ids['questions_ids'][0],length,4)
    assert timing['unpacked_bytes_observed']==stats['unpacked_bytes']
    assert all(layer._awake is None for layer in cache.layers)
    second,_=engine.answer(pipe,cache,ids['questions_ids'][0],length,4)
    assert first==second and all(layer._awake is None for layer in cache.layers)


def test_hold_suite_exactly_five_no_triattention():
    assert list(common.HOLD_METHODS)==['full','kvzip_pack4_hold','none_pack4_hold','snapkv_pack2_hold','restorekv_pack4_hold']
    assert all(c.get('hold_unpacked') for k,c in common.HOLD_METHODS.items() if k!='full')
    assert all(c['press']!='triattention' for c in common.HOLD_METHODS.values())


def test_equivalence_gate_rejects_changed_answer_and_ids(tmp_path):
    old=[row(rid='one'),row(rid='two')]
    new=copy.deepcopy(old)
    a,b=tmp_path/'new.jsonl',tmp_path/'old.jsonl'
    def save():
        a.write_text('\n'.join(map(json.dumps,new))+'\n');b.write_text('\n'.join(map(json.dumps,old))+'\n')
    save();assert checks.equivalent_smoke(a,b)['identical_predictions']==2
    new[0]['prediction']='different';save()
    with pytest.raises(ValueError,match='differs'):checks.equivalent_smoke(a,b)
    new[0]=copy.deepcopy(old[0]);new[0]['record_id']='another';save()
    with pytest.raises(ValueError,match='IDs differ'):checks.equivalent_smoke(a,b)


@pytest.mark.parametrize('change',[{'sessions_that_fit':0},{'stopped_by':'max-sessions'},
                                  {'answer_at_full_occupancy':{'ok':False}}, {'document_tokens':16000}])
def test_capacity_first_gate_rejects_bad_run(change):
    result={'press':'none','pack_bits':None,'sessions_that_fit':10,'document_tokens':8192,
            'stopped_by':'out of memory while building the next session',
            'answer_at_full_occupancy':{'ok':True,'answer':'A document about science.'}}
    assert checks.capacity_first(result)['passed']
    with pytest.raises(ValueError):checks.capacity_first(result|change)


def test_capacity_commands_are_the_requested_ten():
    import final_sprint
    configs=final_sprint.capacity_configs()
    assert len(configs)==10 and len({name for name,_ in configs})==10
    assert configs[0]==('full_8192',['--length','8192','--press','none'])
    assert sum('16384' in args for _,args in configs)==5
    assert all('triattention' not in args for _,args in configs)


@pytest.mark.parametrize('field,value',[('prediction',''),('oom',True),('document_cache_share_measured',.9)])
def test_residual_gate_rejects_failed_smoke(field,value):
    r={'record_id':'a','prediction':'A useful answer.','oom':False,'score':.5,
       'timing':{'ttft_s':1.,'repeats':3},'document_cache_share_measured':.27}
    rows=[r,r|{'record_id':'b'}]
    assert checks.residual_smoke(rows)['passed']
    rows[0]=r|{field:value}
    with pytest.raises(ValueError):checks.residual_smoke(rows)


def test_updater_allows_only_the_three_approved_shared_files(tmp_path):
    import install_hybrid_update as update
    for name in update.SHARED_UPDATES:assert update.safe_target(tmp_path,name)==tmp_path/name
    with pytest.raises(ValueError):update.safe_target(tmp_path,'harness/run_longbench.py')
    f=tmp_path/'harness/serve.py';f.parent.mkdir();f.write_bytes(b'approved')
    m={'base_sources':{'harness/serve.py':update.digest(b'old')},'files':{'harness/serve.py':update.digest(b'approved')}}
    update.validate_base(tmp_path,m)
    f.write_bytes(b'unknown')
    with pytest.raises(ValueError):update.validate_base(tmp_path,m)


@pytest.mark.parametrize('failed',[None,'A','B','C'])
def test_final_queue_checks_then_serial_parts_and_independent_failures(monkeypatch,tmp_path,failed):
    import final_sprint as final
    import lab
    out=tmp_path/'results/final'
    out.mkdir(parents=True)
    assets={'model_revision':common.REVISION,'compressor_repo':final.COMPRESSOR,'compressor_revision':'c'*40}
    (out/'assets.json').write_text(json.dumps(assets))
    monkeypatch.setattr(final,'ROOT',tmp_path)
    monkeypatch.setattr(lab,'preflight',lambda *a:dict(gpu_name='test',gpu_uuid='test'))
    monkeypatch.setattr(lab,'assert_idle',lambda:None)
    monkeypatch.setattr(final,'collect',lambda path:None)
    calls=[]
    def worker(command,**kwargs):
        if str(final.HERE/'lab.py') in command:
            calls.append('A_check' if '--smoke-only' in command else 'A_acquisition')
            return SimpleNamespace(returncode=1 if failed=='A' else 0)
        tool=command[command.index('--tool')+1]
        if tool=='capacity':
            folder=Path(command[command.index('--output-dir')+1]);folder.mkdir(parents=True,exist_ok=True)
            calls.append('B_'+folder.name)
            result={'press':'none','pack_bits':None,'sessions_that_fit':10,'document_tokens':8192,
                    'stopped_by':'out of memory while building the next session',
                    'answer_at_full_occupancy':{'ok':failed!='B','answer':'a valid answer'}}
            (folder/'result.json').write_text(json.dumps(result))
        else:
            smoke='--limit' in command
            calls.append('C_check' if smoke else 'C_acquisition')
            folder=Path(command[command.index('--output-dir')+1]) if smoke else tmp_path/'results/timing/longbench'
            folder.mkdir(parents=True,exist_ok=True)
            r={'record_id':'a','prediction':'answer' if failed!='C' else '', 'oom':False,'score':.5,
               'timing':{'ttft_s':1.,'repeats':3},'document_cache_share_measured':.27}
            (folder/'Llama-3.1-8B-Instruct_residualkv_0.9_timing.jsonl').write_text('\n'.join(map(json.dumps,[r,r|{'record_id':'b'}]))+'\n')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(final.subprocess,'run',worker)
    monkeypatch.setattr(sys,'argv',['final','--check-only','--output-dir',str(out)])
    final.main()
    ready=json.loads((out/'checks.json').read_text())['ready']
    assert ready=={key:key!=failed for key in ('A','B','C')}
    assert calls==['A_check','B_full_8192','C_check']
    calls.clear()
    monkeypatch.setattr(sys,'argv',['final','--run','--output-dir',str(out)])
    final.main()
    if failed!='A':assert calls[0]=='A_acquisition'
    assert 'B_full_8192' not in calls
    assert sum(name.startswith('B_') for name in calls)==(0 if failed=='B' else 9)
    assert ('C_acquisition' in calls)==(failed!='C')
    state=json.loads((out/'queue_status.json').read_text())
    assert state['state']=='finished' and state['all_commands_successful']==(failed is None)
