"""Shared frontier, lineage distances, unique outputs, and one-seed compatibility."""
from collections import Counter
from dataclasses import asdict
import numpy as np
import pytest
from mmmlm.sampling.beam import BeamSearchConfig, beam_search, multi_seed_beam_search
from tests.test_pll_math import FixedLogitsMLM

class RecordingMLM(FixedLogitsMLM):
    def __init__(self,length):
        super().__init__(length,seed=17);self.calls=[]
    def template_logits(self,sequence,positions=None):
        self.calls.append(sequence)
        return super().template_logits(sequence,positions)


def config(**kw):
    return BeamSearchConfig(**dict(edit_budget=5,beam_keep=300,n_final=30,
                                  beam_forward=5,temperature=1.,gumbel=True,seed=17,**kw))


def test_shared_beam_width_and_realized_distances():
    seeds=['ACDEFGHIKL','CCDEFGHIKL','ADDEFGHIKL','ACEEFGHIKL','ACDFFGHIKL']
    model=RecordingMLM(10);mask=np.ones(10,dtype=bool);cfg=config()
    result=multi_seed_beam_search(seeds,model,mask,cfg)
    # Five initial evaluations, then at most five template expansions per depth.
    assert len(model.calls)<=len(seeds)+cfg.edit_budget*cfg.beam_forward
    assert set(model.calls[:len(seeds)])==set(seeds)
    assert len({c.sequence for c in result})==len(result)
    assert not set(seeds)&{c.sequence for c in result}
    counts=Counter(c.edits for c in result)
    assert set(counts)==set(range(1,6))
    assert all(n<=cfg.n_final for n in counts.values())
    for c in result:
        assert c.seed_sequence in seeds
        assert c.edits==sum(a!=b for a,b in zip(c.sequence,c.seed_sequence))
        assert c.edits<=c.depth<=cfg.edit_budget


def test_reproducible_and_duplicate_seeds_do_not_change_search():
    seeds=['ACDEFGHIKL','CCDEFGHIKL'];mask=np.ones(10,dtype=bool)
    a=multi_seed_beam_search(seeds,FixedLogitsMLM(10),mask,config())
    b=multi_seed_beam_search(seeds+[seeds[0]],FixedLogitsMLM(10),mask,config())
    assert [asdict(c) for c in a]==[asdict(c) for c in b]


def test_single_seed_entry_points_match():
    mask=np.ones(10,dtype=bool);seed='ACDEFGHIKL'
    a=beam_search(seed,FixedLogitsMLM(10),mask,config())
    b=multi_seed_beam_search([seed],FixedLogitsMLM(10),mask,config())
    assert [asdict(c) for c in a]==[asdict(c) for c in b]


def test_mutability_is_relative_to_origin():
    seeds=['ACDEFGHIKL','CCDEFGHIKL'];mask=np.array([False]*3+[True]*7)
    result=multi_seed_beam_search(seeds,FixedLogitsMLM(10),mask,config())
    assert result
    for c in result:
        assert all(a==b for i,(a,b) in enumerate(zip(c.sequence,c.seed_sequence)) if not mask[i])


def test_input_validation():
    model=FixedLogitsMLM(10);mask=np.ones(10,dtype=bool)
    with pytest.raises(ValueError,match='At least one'):multi_seed_beam_search([],model,mask,config())
    with pytest.raises(TypeError):multi_seed_beam_search('ACDEFGHIKL',model,mask,config())
    with pytest.raises(ValueError,match='seed length'):multi_seed_beam_search(['AAA'],model,mask,config())
    with pytest.raises(ValueError,match='exceeds'):multi_seed_beam_search(['A'*i+'C'*(10-i) for i in range(6)],model,mask,config())
