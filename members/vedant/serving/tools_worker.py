"""Run the exact imported capacity/ResidualKV scripts with pinned cached assets and provenance."""
import argparse
import json
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from common import ROOT, MODEL, REVISION, sha, source_hashes, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tool',choices=['capacity','residual'],required=True)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--provenance',type=Path,required=True)
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    args=p.parse_args();rest=args.arguments
    if rest[:1]==['--']:rest=rest[1:]
    assets=json.loads(args.assets.read_text())
    if assets['model_revision']!=REVISION:raise ValueError('Unexpected base-model revision')
    import torch
    import transformers
    import huggingface_hub
    from lab import gpu_info
    info=gpu_info()
    target=ROOT/('harness/capacity.py' if args.tool=='capacity' else 'members/charvee/run_residualkv_timing.py')
    metadata={'tool':args.tool,'command':[str(target),*rest],'gpu':info,'assets':assets,
              'source_sha256':sha(target),'sources':source_hashes(),'status':'running'}
    write_json(args.provenance,metadata)
    original_snapshot=huggingface_hub.snapshot_download
    original_pipeline=transformers.pipeline
    def snapshot(repo,*a,**kw):
        if repo==MODEL:revision=REVISION
        elif repo==assets.get('compressor_repo'):revision=assets['compressor_revision']
        else:raise ValueError('Unexpected model download requested by acquisition tool: '+str(repo))
        kw.update(revision=revision,local_files_only=True)
        return original_snapshot(repo,*a,**kw)
    def pipeline(*a,**kw):
        if kw.get('model')!=MODEL:raise ValueError('Capacity tool requested a different model')
        kw['revision']=REVISION
        kw['model_kwargs']={**kw.get('model_kwargs',{}),'local_files_only':True}
        return original_pipeline(*a,**kw)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(huggingface_hub,'snapshot_download',snapshot))
            stack.enter_context(patch.object(transformers,'pipeline',pipeline))
            stack.enter_context(patch.object(sys,'argv',[str(target),*rest]))
            sys.path.insert(0,str(ROOT/'harness'));sys.path.insert(0,str(ROOT/'members/charvee'))
            runpy.run_path(str(target),run_name='__main__')
        metadata['status']='complete'
    except BaseException as error:
        metadata.update(status='failed',error=repr(error))
        raise
    finally:
        write_json(args.provenance,metadata)


if __name__=='__main__':main()
