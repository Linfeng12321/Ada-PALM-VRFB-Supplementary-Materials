from vrfb_release.cli import main,parser
import pytest

def test_cli_help():
    with pytest.raises(SystemExit) as e:main(['--help'])
    assert e.value.code==0

@pytest.mark.parametrize('command',['prepare','train','evaluate','train-component','train-sensitivity','evaluate-component','evaluate-sensitivity','metrics','smoke'])
def test_subcommand_help(command):
    with pytest.raises(SystemExit) as e:main([command,'--help'])
    assert e.value.code==0

def test_persistence_dispatch_is_deterministic(tmp_path,monkeypatch):
    import sys,types
    seen=[]
    stub=types.ModuleType('vrfb_release.evaluate_stream')
    stub.run=lambda *args: seen.append(args) or {'status':'stubbed_dispatch_only'}
    monkeypatch.setitem(sys.modules,'vrfb_release.evaluate_stream',stub)
    monkeypatch.setenv('VRFB_WORKSPACE',str(tmp_path))
    assert main(['evaluate','--dataset','glazkov','--model','Persistence','--seed','123','--workspace',str(tmp_path)])==0
    assert seen==[('glazkov','Persistence',-1,'test')]

def test_preparation_records_real_workspace_protocol(tmp_path,monkeypatch):
    import json,sys,types
    stub=types.ModuleType('vrfb_release.preprocessing')
    stub.prepare_glazkov=lambda *args: {'origin':'synthetic_dispatch_fixture','count':7}
    stub.prepare_self=stub.prepare_montiel=stub.prepare_sandia=stub.prepare_glazkov
    monkeypatch.setitem(sys.modules,'vrfb_release.preprocessing',stub)
    monkeypatch.setenv('VRFB_WORKSPACE',str(tmp_path))
    assert main(['prepare','--dataset','glazkov','--input',str(tmp_path/'fixture.txt'),'--workspace',str(tmp_path)])==0
    result=json.loads((tmp_path/'configs/FROZEN_PROTOCOL.yaml').read_text())
    assert result['prepared_datasets']['glazkov']['count']==7
