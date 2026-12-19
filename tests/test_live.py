import unittest
from spark_profiler import detectors, trace_analyzer
from spark_profiler.live import protection


class LiveTests(unittest.TestCase):
    def test_graph_signature(self):
        name='void humming<MmaOpClass, Shape<(unsigned int)0, (unsigned int)768, (unsigned int)4096>>'
        self.assertEqual(trace_analyzer.bucket(name,'Other'),'MoE / expert GEMM')

    def test_nmse_cost_order(self):
        layers=[dict(layer_idx=i,delta_mib=i) for i in [1,2]]
        scores={'1':dict(nmse=.2),'2':dict(nmse=.3)}
        self.assertEqual(detectors.rank_layers(layers,scores),[1,2])

    def test_runtime_block_guard(self):
        pattern='M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
        scores={'provenance':dict(pattern=pattern)}
        for i,g in enumerate(j for j,c in enumerate(pattern) if c=='E'):
            scores[str(g)]=dict(ordinal=i,checkpoint_layer=g-1,delta_bytes=2**20,
                w13={},w2={},output=dict(nmse=i),nmse_per_GB=i,nmse_per_GiB=i)
        lab=protection(scores,dict(fp3=[dict(log_layer=i) for i in range(27)]))
        sets={s['name']:s for s in lab['sets']}
        self.assertEqual(sets['Production observed']['ordinals'],list(range(19,28)))
        self.assertEqual(sets['Global L2–8']['global_E'],[6,8])
        self.assertEqual(sets['Reference global']['global_E'],[10,33])
        self.assertEqual(len(sets['Best deployable 8']['blocks']),8)
        self.assertNotIn('Best deployable 7',sets)
