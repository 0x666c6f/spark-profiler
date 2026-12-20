"""Module-level coverage for the pieces the CLI flows only touch lightly: weight ledger, memory budget, collector,
measured-only view, legacy detectors on W25 ledgers, the audit launcher scripts and packaging constraints."""
import ast
import contextlib
import io
import json
import math
import os
import re
import runpy
import struct
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import support
from spark_profiler import collector, detectors, live, memory_budget, optimizer, startup_parser, trace_analyzer
from spark_profiler.weight_ledger import MIB, MOE_FORMATS, REFERENCE, headers, ledger

PACKAGE = support.ROOT / 'spark_profiler'
EXPERT = 512 * 4096 * 768           # bytes of one MXFP4 expert tensor: two 4-bit weights per byte
DIM, VOCAB = support.DIM, 262144
MEMINFO = ('MemTotal:       127534080 kB\nMemFree:        20971520 kB\nMemAvailable:   62914560 kB\n'
           'Buffers:           10240 kB\nCached:         31457280 kB\nHugePages_Total:       0\n')
int4 = lambda n: math.ceil(n / 2) + 2 * math.ceil(n / 128)


def setUpModule():
    global WORK, MODEL, RICH, TRACE
    folder = support.scratch()
    unittest.addModuleCleanup(folder.cleanup)
    WORK = Path(folder.name)
    for name in ('model', 'rich'):
        (WORK / name).mkdir()
    MODEL = support.make_model(WORK / 'model')
    RICH = support.rich_model(WORK / 'rich')
    TRACE = support.sample_trace(WORK / 'trace.json')
    (WORK / 'meminfo').write_text(MEMINFO)


class LedgerComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = ledger(RICH)

    def tensor(self, name):
        return self.w['tensors'][name]

    def test_every_component_kind_is_classified(self):
        expected = {
            'layers.0.gdp.wq.weight': ('GDP', 'GDP', 'INT4', int4(DIM * DIM)),
            'layers.0.gdp.conv.weight': ('GDP', 'GDP', 'BF16', 2 * 64 * 64),
            'layers.1.ffn.w1.weight': ('dense', 'dense', 'INT4', int4(DIM * DIM)),
            'layers.5.attention.wq.weight': ('DSA', 'DSA', 'BF16', 2 * DIM * DIM),
            'layers.5.attention.wk.weight': ('DSA', 'DSA', 'FP8', 1024 * DIM),
            'layers.5.attention.indexer.proj.weight': ('DSA', 'DSA indexer', 'FP8', 128 * DIM),
            'layers.5.mlp.shared_experts.w1.weight': ('MoE', 'MoE shared', 'INT4', int4(4096 * DIM)),
            'layers.5.mlp.gate.weight': ('MoE', 'MoE router', 'BF16', 2 * 512 * DIM),
            'layers.5.mlp.proj.weight': ('MoE', 'MoE', 'BF16', 2 * 768 * DIM),
            'layers.5.mlp.experts.weight_scale': ('MoE', 'MoE experts', 'MXFP4', 512 * 4096 * 24),      # ordinal 0 is protected
            'mtp.block.attn.weight': ('mtp', 'mtp', 'BF16', 2 * DIM * DIM),
            'mtp.head.qscale_weight': ('mtp', 'mtp', 'excluded', 0),
            'vision_encoder.patch.weight': ('vision', 'vision', 'BF16', 2 * 1024 * 588),
            'tok_embeddings.weight': ('embed', 'embed', 'BF16', 2 * VOCAB * DIM),
            'norm.weight': ('final', 'final', 'BF16', 2 * DIM),
            'output.weight': ('lm_head', 'lm_head', 'INT4', int4(VOCAB * DIM)),
        }
        for name, (kind, component, fmt, size) in expected.items():
            row = self.tensor(name)
            with self.subTest(tensor=name):
                self.assertEqual((row['layer_kind'], row['component'], row['format'], row['runtime_bytes']), (kind, component, fmt, size))

    def test_fused_blocks_attach_mlp_tensors_to_the_following_expert_layer(self):
        self.assertEqual((self.tensor('layers.5.attention.wq.weight')['checkpoint_idx'], self.tensor('layers.5.attention.wq.weight')['layer_idx']), (5, 5))
        self.assertEqual((self.tensor('layers.5.mlp.gate.weight')['checkpoint_idx'], self.tensor('layers.5.mlp.gate.weight')['layer_idx']), (5, 6))
        self.assertIsNone(self.tensor('norm.weight')['layer_idx'])
        row = self.w['layers'][6]
        self.assertEqual((row['layer_kind'], row['ordinal'], row['packed_format']), ('MoE', 0, 'fp3-H64'))
        self.assertEqual(row['formats']['MXFP4'], EXPERT + 512 * 4096 * 24)
        self.assertEqual(self.w['layers'][5]['layer_kind'], 'DSA')
        self.assertEqual(self.w['layers'][1]['layer_kind'], 'dense')

    def test_totals_reconcile(self):
        w = self.w
        for group in ('formats', 'components'):
            self.assertEqual(sum(r['runtime_bytes'] for r in w[group].values()), w['runtime_bytes'])
            self.assertEqual(sum(r['on_disk_bytes'] for r in w[group].values()), w['on_disk_bytes'])
            for row in w[group].values():
                self.assertEqual(row['runtime_gb'], row['runtime_bytes'] / 1e9)
        self.assertEqual(sum(t['runtime_bytes'] for t in w['tensors'].values()) + w['formats']['Q2']['runtime_bytes'], w['runtime_bytes'])
        self.assertEqual(set(w['active_formats']), set(w['active_bytes']))
        for component, cells in w['active_formats'].items():
            self.assertAlmostEqual(sum(cells.values()), w['active_bytes'][component], places=3)
        self.assertAlmostEqual(w['ceiling'], 273e9 / sum(w['active_bytes'].values()))
        self.assertAlmostEqual(w['unpruned_ceiling'], 273e9 / sum(w['unpruned_bytes'].values()))
        self.assertLess(w['unpruned_ceiling'], w['ceiling'])

    def test_bytes_read_per_decode_step(self):
        a, full = self.w['active_bytes'], self.w['unpruned_bytes']
        routed_runtime = self.w['components']['MoE experts']['runtime_bytes']
        self.assertAlmostEqual(full['MoE experts'], routed_runtime * 10 / 512)
        self.assertAlmostEqual(a['MoE experts'], routed_runtime * 10 / 512 * .65)
        self.assertEqual(a['vision'], 0)                                                   # never read in text decode
        self.assertEqual(a['embed'], 2 * DIM)                                              # one embedding row per token
        self.assertAlmostEqual(a['lm_head'], int4(VOCAB * DIM) * 40704 / VOCAB)            # MTP shortlist rows only
        self.assertEqual(a['Q2'], math.ceil(DIM * VOCAB / 4))
        self.assertEqual(a['MoE shared'], int4(4096 * DIM))                                # shared experts are read in full
        self.assertEqual(a['mtp'], 2 * DIM * DIM)

    def test_moe_and_kv_descriptors(self):
        self.assertEqual(self.w['moe'], dict(num_experts=512, topk=10, layers=28, active_k=6.5,
                                             routed_runtime_bytes=self.w['components']['MoE experts']['runtime_bytes'],
                                             weights_per_expert=2 * 4096 * 768, format='fp3-H64', protected_layers=4))
        self.assertEqual(self.w['kv'], dict(layers=9, kv_bytes_per_token=2048, index_bytes_per_token=128, topk=None))
        self.assertEqual(self.w['kv_bytes_per_token'], 9 * (2048 + 128))
        no_draft = ledger(RICH, mtp=False)
        self.assertEqual((no_draft['kv']['layers'], no_draft['kv_bytes_per_token']), (8, 8 * (2048 + 128)))
        self.assertEqual(no_draft['tensors']['mtp.block.attn.weight']['format'], 'excluded')
        self.assertEqual(no_draft['active_bytes']['mtp'], 0)

    def test_stock_profile_keeps_checkpoint_precision(self):
        stock = ledger(RICH, profile='stock')
        self.assertEqual((stock['prune'], stock['shortlist'], stock['moe']['active_k']), (0, VOCAB, 10))
        self.assertEqual(sorted(stock['formats']), ['BF16', 'FP8', 'MXFP4', 'excluded'])
        self.assertEqual(stock['tensors']['layers.0.gdp.wq.weight']['format'], 'BF16')
        self.assertEqual(stock['tensors']['layers.5.attention.wk.weight']['format'], 'FP8')
        self.assertEqual(stock['comparison']['current_ordinals'], list(range(28)))
        self.assertEqual(stock['active_bytes'], stock['unpruned_bytes'])
        self.assertNotIn('Q2', stock['components'])


class LedgerFormatTests(unittest.TestCase):
    def test_packed_size_per_format(self):
        scale = 512 * 4096 * 24
        expected = dict(fp3=(27 * EXPERT * 3 // 4 + 0 * scale, 'fp3-H64'), W25=(27 * EXPERT * 9 // 16, 'W25-WHT64'), NVFP4=(27 * EXPERT, 'NVFP4'))
        for key, (routed, label) in expected.items():
            w = ledger(RICH, protect=(0,), moe_format=key)
            with self.subTest(format=key):
                self.assertEqual(w['formats'][label]['runtime_bytes'], routed)
                self.assertEqual(w['formats']['MXFP4']['runtime_bytes'], EXPERT + scale)       # the protected layer keeps weights and scales
                self.assertEqual((w['moe_format'], w['moe']['format'], w['moe']['protected_layers']), (key, label, 1))
                self.assertEqual({r['packed_format'] for r in w['layers'] if 'ordinal' in r}, {label})

    def test_scale_bytes_follow_the_format(self):
        scale = 512 * 4096 * 24
        sizes = {key: ledger(RICH, protect=(), moe_format=key)['tensors']['layers.5.mlp.experts.weight_scale'] for key in MOE_FORMATS}
        self.assertEqual({k: (v['format'], v['runtime_bytes']) for k, v in sizes.items()},
                         dict(fp3=('fp3-H64', scale), W25=('W25-WHT64', 0), MXFP4=('MXFP4', scale), NVFP4=('NVFP4', 2 * scale)))

    def test_mxfp4_means_no_repack(self):
        w = ledger(MODEL, protect=(), moe_format='MXFP4')
        self.assertEqual(w['formats']['MXFP4']['runtime_bytes'], 28 * EXPERT)
        self.assertEqual(w['moe']['protected_layers'], 28)
        self.assertEqual({r['delta_mib'] for r in w['layers'] if 'ordinal' in r}, {0})

    def test_promotion_cost_per_layer(self):
        for key, (_, num, den, _) in MOE_FORMATS.items():
            w = ledger(MODEL, moe_format=key)
            rows = [r for r in w['layers'] if 'ordinal' in r]
            with self.subTest(format=key):
                self.assertEqual({r['delta_mib'] for r in rows}, {EXPERT * (1 - num / den) / MIB})
                self.assertEqual({r['mxfp4_mib'] for r in rows}, {EXPERT / MIB})
                self.assertAlmostEqual(rows[0]['delta_ms'], rows[0]['delta_mib'] * MIB * (10 / 512) * .65 / 273e6)

    def test_denser_formats_raise_the_ceiling(self):
        ceilings = [ledger(MODEL, protect=(), moe_format=key)['ceiling'] for key in ('W25', 'fp3', 'MXFP4')]
        self.assertEqual(ceilings, sorted(ceilings, reverse=True))
        self.assertEqual(ledger(MODEL)['moe_format'], 'fp3')
        self.assertEqual(ledger(MODEL, moe_format=None)['formats'].keys(), ledger(MODEL, moe_format='fp3')['formats'].keys())

    def test_candidate_comparison(self):
        c = ledger(MODEL)['comparison']
        self.assertEqual((c['source'], c['candidate_global'], c['non_moe']), ('external_reference', [10, 33], [3, 4, 5, 7, 12, 32]))
        self.assertEqual(c['current_ordinals'], [0, 1, 26, 27])
        c = ledger(MODEL, candidate=(6, 8), protect=(0, 1))['comparison']
        self.assertEqual((c['source'], c['delta_mib'], c['delta_ms'], c['non_moe']), ('user_global', 0, 0, []))
        self.assertEqual(tuple(REFERENCE), (3, 4, 5, 7, 10, 12, 32, 33))

    def test_scores_are_discovered_beside_the_checkpoint(self):
        with support.scratch() as folder:
            model = support.make_model(folder)
            self.assertIsNone(ledger(model)['comparison']['local_scores'])
            (model / 'sensitivity_scores.json').write_text(json.dumps({'6': dict(nmse=.5)}))
            self.assertEqual(ledger(model)['comparison']['local_scores'], {'6': dict(nmse=.5)})
            other = model / 'other.json'
            other.write_text(json.dumps({'8': dict(nmse=.1)}))
            self.assertEqual(ledger(model, scores=other)['comparison']['local_scores'], {'8': dict(nmse=.1)})
            with self.assertRaises(FileNotFoundError):
                ledger(model, scores=model / 'missing.json')


class LedgerValidationTests(unittest.TestCase):
    def test_argument_validation(self):
        with self.assertRaises(ValueError) as caught:
            ledger(MODEL, moe_format='Q1')
        self.assertIn("Unknown MoE format 'Q1' (use one of fp3, W25, MXFP4, NVFP4)", str(caught.exception))
        for kwargs in (dict(protect=(28,)), dict(protect=(-1,)), dict(prune=-.1), dict(prune=1.01), dict(shortlist=0), dict(shortlist=VOCAB + 1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ledger(MODEL, **kwargs)
        self.assertEqual(ledger(MODEL, prune=1)['active_bytes']['MoE experts'], 0)
        self.assertEqual(ledger(MODEL, shortlist=VOCAB)['active_bytes']['lm_head'], int4(VOCAB * DIM))

    def shard(self, folder, header, size, index=None, name='consolidated-001.safetensors', pad=0):
        data = json.dumps(header).encode()
        with (Path(folder) / name).open('wb') as stream:
            stream.write(struct.pack('<Q', len(data)) + data)
            stream.truncate(8 + len(data) + size + pad)
        (Path(folder) / 'params.json').write_text(json.dumps(support.PARAMS))
        index = index if index is not None else dict(metadata=dict(total_size=size), weight_map={k: name for k in header if k != '__metadata__'})
        (Path(folder) / 'consolidated.safetensors.index.json').write_text(json.dumps(index))
        return Path(folder)

    def test_header_metadata_is_ignored(self):
        with support.scratch() as folder:
            root = self.shard(folder, {'__metadata__': dict(format='pt'), 'norm.weight': dict(shape=[4], dtype='BF16', data_offsets=[0, 8])}, 8)
            self.assertEqual(list(headers(root)), [('norm.weight', [4], 'BF16', 8)])

    def test_corrupt_shards_are_rejected(self):
        a = dict(shape=[4], dtype='BF16', data_offsets=[0, 8])
        b = dict(shape=[4], dtype='BF16', data_offsets=[8, 16])
        cases = {
            'gap between tensors': lambda f: self.shard(f, {'a': a, 'b': dict(b, data_offsets=[9, 17])}, 17),
            'negative extent': lambda f: self.shard(f, {'a': dict(a, data_offsets=[0, -8])}, 0),
            'tensor mapped to another shard': lambda f: self.shard(f, {'a': a}, 8, dict(metadata=dict(total_size=8), weight_map={'a': 'consolidated-002.safetensors'})),
            'trailing bytes': lambda f: self.shard(f, {'a': a}, 8, pad=4),
            'index total differs': lambda f: self.shard(f, {'a': a}, 8, dict(metadata=dict(total_size=9), weight_map={'a': 'consolidated-001.safetensors'})),
            'tensor missing from shards': lambda f: self.shard(f, {'a': a}, 8, dict(metadata=dict(total_size=8),
                                                               weight_map={'a': 'consolidated-001.safetensors', 'ghost': 'consolidated-001.safetensors'})),
        }
        for label, build in cases.items():
            with self.subTest(case=label), support.scratch() as folder:
                with self.assertRaises(ValueError):
                    list(headers(build(folder)))
        with support.scratch() as folder:
            root = self.shard(folder, {'a': a}, 8)
            (root / 'consolidated-001.safetensors').write_bytes(struct.pack('<Q', 200_000_000))
            with self.assertRaises(ValueError) as caught:
                list(headers(root))
            self.assertEqual(str(caught.exception), 'Invalid header size')
        with support.scratch() as folder:
            root = self.shard(folder, {'a': a}, 8, dict(metadata=dict(total_size=8), weight_map={}))
            with self.assertRaises(KeyError):
                list(headers(root))

    def test_multiple_shards(self):
        with support.scratch() as folder:
            folder = Path(folder)
            names = [f'layers.{i - 1}.mlp.experts.weight' for i, kind in enumerate(support.PATTERN) if kind == 'E']
            expert = lambda k: dict(shape=[512, 4096, 768], dtype='U8', data_offsets=[k * EXPERT, (k + 1) * EXPERT])
            first = {name: expert(k) for k, name in enumerate(names[:14])}
            second = {name: expert(k) for k, name in enumerate(names[14:])}
            second['output.weight'] = dict(shape=[VOCAB, DIM], dtype='BF16', data_offsets=[14 * EXPERT, 14 * EXPERT + 2 * VOCAB * DIM])
            total = 28 * EXPERT + 2 * VOCAB * DIM
            self.shard(folder, second, 14 * EXPERT + 2 * VOCAB * DIM, name='consolidated-002.safetensors')
            self.shard(folder, first, 14 * EXPERT, dict(metadata=dict(total_size=total),
                                                        weight_map=dict({n: 'consolidated-001.safetensors' for n in first},
                                                                        **{n: 'consolidated-002.safetensors' for n in second})))
            w = ledger(folder, protect=())
            self.assertEqual(w['on_disk_bytes'], total)
            self.assertEqual(len(w['tensors']), 29)
            self.assertEqual(w['runtime_bytes'], ledger(MODEL, protect=())['runtime_bytes'])       # same model, one shard or two

    def test_checkpoint_missing_an_expert_layer(self):
        with support.scratch() as folder:
            self.shard(folder, {'layers.5.mlp.experts.weight': dict(shape=[512, 4096, 768], dtype='U8', data_offsets=[0, EXPERT]),
                                'output.weight': dict(shape=[VOCAB, DIM], dtype='BF16', data_offsets=[EXPERT, EXPERT + 2 * VOCAB * DIM])},
                       EXPERT + 2 * VOCAB * DIM)
            with self.assertRaises(ValueError) as caught:
                ledger(folder)
        self.assertEqual(str(caught.exception), 'Checkpoint has no routed expert tensors for MoE pattern index 8, 10, 13, 15, 17, 19, 22, 24 …')


class MemoryBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = ledger(MODEL)

    def test_budget_from_meminfo(self):
        profile = {'GDP_peak_increment_bytes': 100, 'MoE_peak_increment_bytes': 700, 'GDP_peak_less_live_output_delta_bytes': 9000, 'scope': 'x'}
        b = memory_budget.budget(self.w, profile, WORK / 'meminfo', 12 * 2**30, 1000)
        kb = 1024
        self.assertEqual((b['total'], b['available'], b['cached'], b['free']), (127534080 * kb, 62914560 * kb, 31457280 * kb, 20971520 * kb))
        self.assertEqual(b['other_including_model'], b['total'] - b['cached'] - b['free'])
        self.assertEqual(b['scratch'], {'GDP_peak_increment_bytes': 100, 'MoE_peak_increment_bytes': 700})
        self.assertEqual((b['kv_virtual'], b['kv_used_estimate'], b['kv_committed']), (12 * 2**30, 1000 * 19584, None))
        self.assertEqual(b['scenario_remaining'], b['total'] - self.w['runtime_bytes'] - 12 * 2**30 - 700)
        self.assertEqual(b['formats'], {k: v['runtime_bytes'] for k, v in self.w['formats'].items()})
        self.assertEqual(b['weights'], self.w['runtime_bytes'])

    def test_budget_defaults_and_missing_fields(self):
        b = memory_budget.budget(self.w, {}, WORK / 'meminfo')
        self.assertEqual((b['kv_virtual'], b['kv_used_estimate'], b['scratch']), (16 * 2**30, None, {}))
        self.assertEqual(b['scenario_remaining'], b['total'] - self.w['runtime_bytes'] - 16 * 2**30)
        self.assertEqual(memory_budget.budget(self.w, {}, WORK / 'meminfo', tokens=0)['kv_used_estimate'], 0)
        partial = WORK / 'partial-meminfo'
        partial.write_text('MemTotal: 100 kB\nMemAvailable: 50 kB\n')
        with self.assertRaises(KeyError):
            memory_budget.budget(self.w, {}, partial)
        with self.assertRaises(FileNotFoundError):
            memory_budget.budget(self.w, {}, WORK / 'absent')

    def test_ram_breakdown_shapes(self):
        gib = 2**30
        self.assertIsNone(memory_budget.ram_breakdown(None))
        self.assertIsNone(memory_budget.ram_breakdown([1, 2]))
        self.assertIsNone(memory_budget.ram_breakdown({}))
        self.assertIsNone(memory_budget.ram_breakdown(dict(weights=True)))
        self.assertIsNone(memory_budget.ram_breakdown(dict(weights_gib=None, label='x')))
        self.assertEqual(memory_budget.ram_breakdown(dict(weights_gib=40, kv_gib=12.5, extra_gib=1, label='prod')),
                         dict(weights_gib=40, kv_gib=12.5, scratch_gib=None, label='prod'))
        self.assertEqual(memory_budget.ram_breakdown(dict(weights=40 * gib, kv_virtual=16 * gib, scratch={'a': gib, 'b': 3 * gib})),
                         dict(weights_gib=40.0, kv_gib=16.0, scratch_gib=3.0, kv_basis='reservation', label=None))
        self.assertEqual(memory_budget.ram_breakdown(dict(weights=40 * gib, kv_virtual=16 * gib, kv_used_estimate=gib // 2, scratch=gib)),
                         dict(weights_gib=40.0, kv_gib=0.5, scratch_gib=1.0, kv_basis='used_estimate', label=None))
        self.assertEqual(memory_budget.ram_breakdown(dict(kv_virtual=2 * gib, scratch={}))['scratch_gib'], 0.0)
        full = memory_budget.ram_breakdown(memory_budget.budget(self.w, {}, WORK / 'meminfo', tokens=8192))
        self.assertEqual((full['kv_basis'], full['weights_gib']), ('used_estimate', round(self.w['runtime_bytes'] / gib, 3)))

    def test_kv_headroom_states_and_reserve(self):
        self.assertIsNone(memory_budget.kv_headroom(121.6, None))
        self.assertIsNone(memory_budget.kv_headroom(121.6, True))
        self.assertIsNone(memory_budget.kv_headroom(121.6, '60'))
        states = {h: memory_budget.kv_headroom(121.625, h)['state'] for h in (5, 19.99, 20, 39.99, 40, 90)}
        self.assertEqual(states, {5: 'tight', 19.99: 'tight', 20: 'balanced', 39.99: 'balanced', 40: 'opportunity', 90: 'opportunity'})
        h = memory_budget.kv_headroom(121.625, 60.0)
        self.assertEqual((h['reserve_gib'], h['convertible_gib']), (round(.15 * 121.625, 3), round(60 - .15 * 121.625, 3)))     # 15% of RAM beats 16 GiB
        self.assertEqual((h['pool_gib'], h['proposed_pool_gib'], h['growth_x'], h['bytes_per_token'], h['extra_tokens']), (None,) * 5)
        small = memory_budget.kv_headroom(64, 30.0)
        self.assertEqual((small['reserve_gib'], small['convertible_gib']), (16, 14.0))
        self.assertEqual(memory_budget.kv_headroom(None, 30.0)['reserve_gib'], 16)
        self.assertEqual(memory_budget.kv_headroom(121.625, 60.0, reserve_gib=8)['convertible_gib'], 52.0)
        self.assertEqual((memory_budget.TIGHT_GIB, memory_budget.OPPORTUNITY_GIB, memory_budget.RESERVE_GIB), (20, 40, 16))

    def test_kv_headroom_converts_to_pool_and_tokens(self):
        h = memory_budget.kv_headroom(121.625, 60.0, pool_gib=12, bytes_per_token=6262.1)
        convertible = 60 - .15 * 121.625
        self.assertEqual((h['pool_gib'], h['proposed_pool_gib'], h['growth_x']), (12, round(12 + convertible, 3), round((12 + convertible) / 12, 2)))
        self.assertEqual(h['extra_tokens'], int(convertible * 2**30 / 6262.1))
        tight = memory_budget.kv_headroom(121.625, 10.0, pool_gib=12, bytes_per_token=6262.1)
        self.assertEqual((tight['state'], tight['convertible_gib'], tight['proposed_pool_gib'], tight['growth_x'], tight['extra_tokens']),
                         ('tight', 0.0, 12.0, 1.0, 0))
        for pool, per_token in ((0, 0), (-1, -5), (None, None), ('12', '1')):
            h = memory_budget.kv_headroom(121.625, 60.0, pool_gib=pool, bytes_per_token=per_token)
            self.assertEqual((h['pool_gib'], h['extra_tokens']), (None, None))


class FakeResponse:
    def __init__(self, status, body):
        self.status, self.body = status, body

    def read(self):
        return self.body


class FakeConnection:
    """Stands in for http.client.HTTPConnection: records every request, never opens a socket."""
    log, status, open_connections = [], {}, 0
    body = b'vllm:num_requests_running{engine="0"} 2\nvllm:generation_tokens_total 10\n'

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.timeout = host, port, timeout
        FakeConnection.open_connections += 1

    def request(self, method, path):
        self.call = (method, path)
        FakeConnection.log.append((method, path, self.host, self.port, self.timeout))

    def getresponse(self):
        return FakeResponse(FakeConnection.status.get(self.call[1], 200), FakeConnection.body)

    def close(self):
        FakeConnection.open_connections -= 1


class CollectorTests(unittest.TestCase):
    def setUp(self):
        FakeConnection.log, FakeConnection.status, FakeConnection.open_connections = [], {}, 0
        patch = mock.patch.object(collector, 'HTTPConnection', FakeConnection)
        patch.start()
        self.addCleanup(patch.stop)

    def test_perf_and_nsys_wrap_the_workload(self):
        with support.scratch() as folder, mock.patch.object(subprocess, 'run') as run:
            out = Path(folder) / 'cap/nested'
            self.assertIsNone(collector.capture(out, 8000, 5, 'perf', ['python3', 'w.py']))
            self.assertIsNone(collector.capture(str(out), 8000, 5, 'nsys', ['python3', 'w.py', '--x']))
            self.assertTrue(out.is_dir())
        (perf, perf_kw), (nsys, nsys_kw) = [(c.args[0], c.kwargs) for c in run.call_args_list]
        self.assertEqual(perf, ['perf', 'record', '-g', '-o', str(out / 'perf.data'), '--', 'python3', 'w.py'])
        self.assertEqual(nsys, ['nsys', 'profile', '--cuda-graph-trace=node', '-o', str(out / 'profile'), 'python3', 'w.py', '--x'])
        for kw in (perf_kw, nsys_kw):
            self.assertTrue(kw['check'])
            self.assertEqual(kw['env']['PYTHONPERFSUPPORT'], '1')
            self.assertEqual(kw['env'].get('PATH'), os.environ.get('PATH'))
        self.assertEqual(FakeConnection.log, [])               # profiler modes never touch the serving port

    def test_profiler_modes_need_a_command(self):
        for mode in ('perf', 'nsys'):
            with support.scratch() as folder, mock.patch.object(subprocess, 'run') as run:
                with self.assertRaises(ValueError) as caught:
                    collector.capture(folder, 8000, 5, mode, [])
                self.assertEqual(str(caught.exception), 'Supply a workload command')
                run.assert_not_called()

    def test_failed_workload_propagates(self):
        with support.scratch() as folder, mock.patch.object(subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'perf')):
            with self.assertRaises(subprocess.CalledProcessError):
                collector.capture(folder, 8000, 5, 'perf', ['false'])

    def test_sample_mode_only_reads_metrics(self):
        with support.scratch() as folder:
            collector.capture(folder, 8123, .05, 'sample', [])
            folder = Path(folder)
            records = [json.loads(line) for line in (folder / 'telemetry.jsonl').read_text().splitlines()]
            metrics, meminfo = sorted(folder.glob('*.metrics')), sorted(folder.glob('*.meminfo'))
            self.assertEqual(metrics[0].read_bytes(), FakeConnection.body)
            self.assertIn(b'MemTotal', meminfo[0].read_bytes())
        self.assertTrue(records)
        self.assertEqual(len(records), len(metrics))
        self.assertEqual(len(metrics), len(meminfo))
        self.assertEqual({(m, p) for m, p, *_ in FakeConnection.log}, {('GET', '/metrics')})
        self.assertEqual({(h, port, t) for _, _, h, port, t in FakeConnection.log}, {('127.0.0.1', 8123, 30)})
        self.assertEqual(FakeConnection.open_connections, 0)
        first = records[0]
        self.assertEqual((first['kind'], first['metrics']['vllm:num_requests_running'], first['metrics']['vllm:generation_tokens_total']),
                         ('snapshot', 2.0, 10.0))
        self.assertIn('node_memory_MemAvailable_bytes', first['metrics'])
        self.assertEqual(first['ts'], round(int(metrics[0].stem) / 1e9, 3))

    def test_vllm_mode_brackets_the_capture_with_profile_calls(self):
        with support.scratch() as folder:
            collector.capture(folder, 8000, .05, 'vllm', [])
        calls = [(m, p) for m, p, *_ in FakeConnection.log]
        self.assertEqual(calls[0], ('POST', '/start_profile'))
        self.assertEqual(calls[-1], ('POST', '/stop_profile'))
        self.assertEqual(set(calls[1:-1]), {('GET', '/metrics')})
        self.assertEqual(FakeConnection.open_connections, 0)

    def test_zero_duration_captures_nothing(self):
        with support.scratch() as folder:
            collector.capture(folder, 8000, 0, 'vllm', [])
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [])
        self.assertEqual([(m, p) for m, p, *_ in FakeConnection.log], [('POST', '/start_profile'), ('POST', '/stop_profile')])

    def test_http_errors_stop_the_capture_and_still_stop_the_profiler(self):
        FakeConnection.status = {'/metrics': 503}
        with support.scratch() as folder:
            with self.assertRaises(RuntimeError) as caught:
                collector.capture(folder, 8000, 5, 'vllm', [])
            self.assertEqual(list(Path(folder).glob('*.metrics')), [])
        self.assertEqual(caught.exception.args[0], ('metrics', 503))
        self.assertEqual([(m, p) for m, p, *_ in FakeConnection.log], [('POST', '/start_profile'), ('GET', '/metrics'), ('POST', '/stop_profile')])
        self.assertEqual(FakeConnection.open_connections, 0)
        FakeConnection.log, FakeConnection.status = [], {'/start_profile': 404}
        with support.scratch() as folder, self.assertRaises(RuntimeError) as caught:
            collector.capture(folder, 8000, 5, 'vllm', [])
        self.assertEqual(caught.exception.args[0], ('start_profile', 404))
        self.assertEqual(len(FakeConnection.log), 1)             # profiling never started, so nothing to stop

    def test_connection_failure_closes_the_socket(self):
        def refuse(self, method, path):
            raise ConnectionRefusedError(111, 'Connection refused')
        with support.scratch() as folder, mock.patch.object(FakeConnection, 'request', refuse):
            with self.assertRaises(ConnectionRefusedError):
                collector.capture(folder, 8000, 5, 'sample', [])
        self.assertEqual(FakeConnection.open_connections, 0)


def analyzed_report(weights=None, scores=None, startup=True):
    profile = json.loads((support.SAMPLE / 'prefill_profile.json').read_text())
    w = weights or ledger(MODEL, scores=scores)
    trace = trace_analyzer.analyze(TRACE, profile, [], json.loads((MODEL / 'params.json').read_text()))
    report = dict(weights=w, trace=trace, profile=profile, memory=memory_budget.budget(w, profile, WORK / 'meminfo', 16 * 2**30, 8192),
                  startup=startup_parser.parse(support.SAMPLE / 'startup.txt') if startup else {})
    report['detectors'] = detectors.detect(report)
    return report


def audit_scores():
    scores = {'provenance': dict(pattern=support.PATTERN)}
    for i, g in enumerate(j for j, c in enumerate(support.PATTERN) if c == 'E'):
        scores[str(g)] = dict(ordinal=i, checkpoint_layer=g - 1, delta_bytes=2**20, nmse=float(i), w13=dict(nmse=.1), w2=dict(nmse=.2),
                              output=dict(nmse=float(i)), nmse_per_GB=float(i), nmse_per_GiB=float(i))
    return scores


class MeasuredViewTests(unittest.TestCase):
    def test_measured_strips_model_estimates(self):
        report = analyzed_report()
        self.assertTrue(any(k.startswith('estimated') for row in report['trace']['rows'] for k in row))
        request = dict(phase='prefill', wall_ns=2.4e9, prompt_tok_s_http=3400.0)
        live.measured(report, request)
        self.assertIs(report['live'], request)
        self.assertEqual(report['weights'], dict(profile='prod', comparison={}, layers=[]))
        self.assertEqual(sorted(report['memory']), ['available', 'cached', 'free', 'other_including_model', 'total'])
        for row in report['trace']['rows'] + report['trace']['buckets']:
            self.assertFalse([k for k in row if k.startswith(('estimated', 'effective_gbs')) or k.endswith('_peak_pct') or k == 'bottleneck'])
        self.assertIn('273 GB/s reference are unavailable', report['trace']['traffic_note'])
        by_id = {d['id']: d for d in report['detectors']}
        self.assertEqual(sorted(by_id['weight_bw_waste']['evidence']), ['startup_fp3_markers', 'trace_fp3', 'trace_int4'])
        self.assertEqual(by_id['weight_bw_waste']['estimated_impact'], '')
        self.assertEqual(sorted(by_id['lm_head_mtp_bw']['evidence']), ['dim', 'production_shortlist_rows', 'vocab'])
        self.assertEqual(by_id['layer_quant_sensitivity']['summary'], 'No local measurements')
        self.assertEqual(by_id['layer_quant_sensitivity']['evidence'], [])
        self.assertEqual(sorted(by_id['moe_routing_sparse_w2']['evidence']), ['grids'])
        self.assertEqual(sorted(by_id['sm121_tiling_act_math']['evidence']), ['clamped_relu2_ms'])
        self.assertEqual(sorted(by_id['unified_mem_cold_load']['evidence']), ['memory', 'startup'])
        self.assertEqual(by_id['unified_mem_cold_load']['evidence']['startup']['total_s'], 132)
        self.assertIn('top_pairs', by_id['pdl_overlap_guard']['evidence'])          # measured rows are left alone
        json.dumps(report, allow_nan=False)

    def test_measured_with_local_audit_builds_the_protection_lab(self):
        with support.scratch() as folder:
            path = Path(folder) / 'scores.json'
            path.write_text(json.dumps(audit_scores()))
            report = analyzed_report(scores=path)
        live.measured(report, dict(phase='decode'))
        lab = report['weights']['comparison']
        self.assertEqual(sorted(lab), ['delta_bytes', 'note', 'ranking', 'sets'])
        self.assertEqual(report['weights']['layers'], lab['ranking'])
        self.assertEqual([r['ordinal'] for r in lab['ranking'][:3]], [27, 26, 25])
        quality = next(d for d in report['detectors'] if d['id'] == 'layer_quant_sensitivity')
        self.assertEqual(quality['summary'], lab['note'])
        self.assertEqual(quality['evidence'], lab['sets'])
        self.assertEqual(quality['recommendation'], 'Compare deployable block sets in Protection Lab.')
        names = [s['name'] for s in lab['sets']]
        self.assertEqual(names[:5], ['Production observed', 'Literal ordinals 0,1,26,27', 'Ordinals 2–8', 'Global L2–8', 'Reference global'])
        for s in lab['sets']:
            self.assertAlmostEqual(s['vs_prod_GiB'], s['GiB'] - lab['sets'][0]['GiB'])
            self.assertEqual(s['GiB'], len(s['ordinals']) * 2**20 / 2**30)

    def test_ranking_after_measured_keeps_only_measured_findings(self):
        report = analyzed_report()
        live.measured(report, dict(phase='prefill'))
        ranked = optimizer.optimize(report)
        total = len(ranked['findings'])
        estimates = [f['id'] for f in ranked['findings'] if f['impact']['kind'] != 'measured']
        optimizer.measured_only(ranked)
        self.assertTrue(ranked['measured_only'])
        self.assertEqual(sorted(ranked['dropped_estimates']), sorted(estimates))
        self.assertEqual(len(ranked['findings']), total - len(estimates))
        self.assertEqual({f['impact']['kind'] for f in ranked['findings']}, {'measured'})
        self.assertEqual([f['priority_rank'] for f in ranked['findings']], list(range(1, len(ranked['findings']) + 1)))
        s = ranked['summary']
        self.assertEqual((s['total'], s['estimated'], s['measured']), (len(ranked['findings']), 0, s['detected']))
        self.assertEqual(s['top'], [f['id'] for f in ranked['findings'] if f['status'] == 'DETECTED'][:3])
        self.assertTrue(all(f['estimated_impact'].startswith('[MEASURED] ') for f in ranked['findings']))


class LegacyDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = analyzed_report()

    def detect(self, weights, rename=None, startup=None):
        trace = self.base['trace']
        if rename:
            trace = dict(trace, rows=[dict(r, name=rename(r['name'])) for r in trace['rows']])
        report = dict(self.base, weights=weights, trace=trace, startup=self.base['startup'] if startup is None else startup)
        return {d['id']: d for d in detectors.detect(report)}

    def test_w25_ledger_counts_as_packed(self):
        w25 = ledger(MODEL, moe_format='W25', protect=())
        row = self.detect(w25)['weight_bw_waste']
        self.assertEqual((row['status'], row['summary']), ('MITIGATED', 'Modeled W25 experts and INT4 projections.'))
        self.assertIn('W25-WHT64', row['evidence']['formats'])
        self.assertIn('GB below checkpoint', row['estimated_impact'])
        fp3 = self.detect(ledger(MODEL))['weight_bw_waste']
        self.assertEqual((fp3['status'], fp3['summary']), ('MITIGATED', 'Modeled fp3 experts and INT4 projections.'))
        self.assertGreater(row['evidence']['ceiling_tok_s'], fp3['evidence']['ceiling_tok_s'])

    def test_trace_or_startup_must_confirm_the_packed_formats(self):
        w25 = ledger(MODEL, moe_format='W25', protect=())
        no_fp3 = lambda name: name.replace('FloatingPointType<3u, 0u, 2u>', 'FloatingPointType<4u, 2u, 1u>')
        self.assertTrue(self.base['detectors'][0]['evidence']['trace_fp3'])
        unconfirmed = self.detect(w25, rename=no_fp3, startup={})['weight_bw_waste']
        self.assertEqual((unconfirmed['status'], unconfirmed['evidence']['trace_fp3']), ('INFO', False))
        # A W25 kernel signature confirms the format without any fp3 marker.
        signed = self.detect(w25, rename=lambda n: no_fp3(n).replace('humming', 'humming_wht64_ldlq', 1), startup={})['weight_bw_waste']
        self.assertEqual(signed['status'], 'MITIGATED')
        # Startup fp3 repack markers also confirm it when the trace is silent.
        self.assertEqual(self.detect(w25, rename=no_fp3)['weight_bw_waste']['status'], 'MITIGATED')
        no_int4 = lambda name: name.replace('IntegerType<false, 4u>', 'IntegerType<false, 8u>')
        self.assertEqual(self.detect(w25, rename=no_int4)['weight_bw_waste']['status'], 'INFO')

    def test_unpacked_profiles_are_detected(self):
        stock = ledger(MODEL, profile='stock')
        row = self.detect(stock)['weight_bw_waste']
        self.assertEqual((row['status'], row['summary']), ('DETECTED', 'Higher precision weights increase decode traffic.'))
        mx = self.detect(ledger(MODEL, moe_format='MXFP4'))['weight_bw_waste']
        self.assertEqual(mx['status'], 'DETECTED')            # MXFP4 experts: no sub-4-bit format in the ledger

    def test_demangled_names_are_normalized(self):
        style = lambda name: re.sub(r'(\d+)u\b', r'(unsigned int)\1', name).replace('false', '(bool)0')
        row = self.detect(ledger(MODEL), rename=style, startup={})['weight_bw_waste']
        self.assertEqual((row['evidence']['trace_fp3'], row['evidence']['trace_int4'], row['status']), (True, True, 'MITIGATED'))

    def test_rank_layers_score_keys(self):
        layers = [dict(layer_idx=6, delta_mib=384), dict(layer_idx=8, delta_mib=384), dict(layer_idx=10, delta_mib=0), dict(layer_idx=12, delta_mib=384)]
        scores = {'6': dict(kl=.1), 'L08': dict(delta_kl=.5, kl=.01), '10': 9.0, '12': 'n/a'}
        self.assertEqual(detectors.rank_layers(layers, scores), [8, 6])
        self.assertEqual(detectors.rank_layers(layers, {'6': .2, '8': .1, '12': dict(nmse=.3)}), [12, 6, 8])
        self.assertEqual(detectors.rank_layers(layers, {}), [])

    def test_serving_rows_follow_the_node_summary(self):
        from spark_profiler import monitoring as mon
        rows = []
        add = lambda *a: rows.append(dict(zip(('id', 'category', 'title', 'status', 'severity', 'flags', 'evidence', 'summary', 'impact'), a)))
        tight = mon.local_summary(support.Scenario(mem_available_gib=[60, 30, 12, 8, 8, 20, 40, 60, 60, 60, 60, 60]).snapshots(), 'spark-a')
        detectors.serving(tight, add)
        self.assertEqual([(r['id'], r['status'], r['severity']) for r in rows],
                         [('mtp_concurrency_variance', 'INFO', 'medium'), ('long_prefill_ram', 'DETECTED', 'high')])
        self.assertEqual(rows[0]['impact'], '0.0 pp spread across c1/c4/c8+')
        self.assertEqual(rows[1]['evidence']['host_ram']['min_available_gib'], 8.0)
        rows.clear()
        detectors.serving({}, add)
        self.assertEqual([(r['status'], r['summary'] if r['id'].startswith('mtp') else r['impact']) for r in rows],
                         [('INFO', 'No MTP telemetry'), ('INFO', 'Segmented TTFT unavailable')])
        full = self.detect(ledger(MODEL))
        self.assertNotIn('mtp_concurrency_variance', full)            # only emitted when the report carries monitoring data
        with_node = detectors.detect(dict(self.base, monitoring=dict(node=tight)))
        self.assertEqual([d['id'] for d in with_node][-2:], ['mtp_concurrency_variance', 'long_prefill_ram'])


class AuditLauncherTests(unittest.TestCase):
    def test_run_audit_launches_calibration_then_the_gpu_audit(self):
        env = dict(VLLM_ML5_ONLINE_MXFP8='1', VLLM_ML5_FP8_LM_HEAD='1', VLLM_ML5_MTP_INT4_HEAD='1', KEEP_ME='yes')
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, 'argv', ['run_audit.py', '/models/nemochonk']), \
                mock.patch.object(subprocess, 'run') as run:
            runpy.run_path(str(PACKAGE / 'run_audit.py'), run_name='__main__')
            self.assertEqual(os.environ.get('VLLM_ML5_ONLINE_MXFP8'), '1')      # only the child environment is edited
        self.assertEqual([Path(c.args[0][2]).name for c in run.call_args_list], ['calibrate.py', 'audit_gpu.py'])
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:2], [sys.executable, '-Bu'])
            self.assertTrue(Path(call.args[0][2]).is_file())
            self.assertTrue(call.kwargs['check'])
            child = call.kwargs['env']
            self.assertEqual((child['MODEL'], child['PYTHONDONTWRITEBYTECODE'], child['KEEP_ME']), ('/models/nemochonk', '1', 'yes'))
            self.assertEqual({k: child[k] for k in child if k.startswith('VLLM_ML5_')},
                             dict(VLLM_ML5_ONLINE_INT4='1', VLLM_ML5_INT4_LM_HEAD='1', VLLM_ML5_INT4_MSE_CLIP='1', VLLM_ML5_KEEP_ATTN='1',
                                  VLLM_ML5_KEEP_LATENT='1', VLLM_ML5_INT4_GROUP_SIZE='32'))

    def test_run_audit_stops_when_calibration_fails(self):
        with mock.patch.object(sys, 'argv', ['run_audit.py', '/m']), \
                mock.patch.object(subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'calibrate')) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                runpy.run_path(str(PACKAGE / 'run_audit.py'), run_name='__main__')
        self.assertEqual(run.call_count, 1)
        with mock.patch.object(sys, 'argv', ['run_audit.py']), mock.patch.object(subprocess, 'run') as run:
            with self.assertRaises(IndexError):
                runpy.run_path(str(PACKAGE / 'run_audit.py'), run_name='__main__')
        run.assert_not_called()

    def fake_vllm(self, calls=28, tokens=7):
        """Stand-in torch / vllm modules: just enough surface for calibrate.py, no GPU and no model."""
        state = dict(saved=[], llm=[], sampling=[])

        class Tensor:
            def __init__(self, n):
                self.n, self.shape = n, (n, 4)

            def __len__(self):
                return self.n

            def cpu(self):
                return self

            def clone(self):
                return Tensor(self.n)

        class Experts:
            def apply(self, hidden_states, topk_ids, topk_weights, apply_router_weight_on_input=False):
                return 'expert output'

        class LLM:
            def __init__(self, **kwargs):
                state['llm'].append(kwargs)

            def generate(self, prompts, params):
                total = tokens * len(prompts)
                for _ in range(calls):
                    assert Experts().apply(hidden_states=Tensor(total), topk_ids=Tensor(total), topk_weights=Tensor(total),
                                           apply_router_weight_on_input=False) == 'expert output'
                return [types.SimpleNamespace(prompt_token_ids=list(range(tokens))) for _ in prompts]

        torch = types.ModuleType('torch')
        torch.save = lambda obj, path: state['saved'].append((obj, path))
        vllm = types.ModuleType('vllm')
        vllm.LLM = LLM
        vllm.SamplingParams = lambda **kw: state['sampling'].append(kw) or kw
        modules = {'torch': torch, 'vllm': vllm}
        path = 'vllm.model_executor.layers.fused_moe.experts.fused_humming_moe'
        for i in range(2, len(path.split('.')) + 1):
            modules['.'.join(path.split('.')[:i])] = types.ModuleType('.'.join(path.split('.')[:i]))
        modules[path].HummingIndexedExperts = Experts
        return state, modules, Experts

    def run_calibrate(self, folder, **kw):
        state, modules, experts = self.fake_vllm(**kw)
        out, cwd = io.StringIO(), os.getcwd()
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, dict(MODEL='/models/nemochonk')), contextlib.redirect_stdout(out):
            os.chdir(folder)
            try:
                runpy.run_path(str(PACKAGE / 'calibrate.py'), run_name='__main__')
                state['multiprocessing'] = os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']
            finally:
                os.chdir(cwd)
        return state, out.getvalue(), experts

    def test_calibrate_records_expert_inputs(self):
        with support.scratch() as folder:
            state, stdout, experts = self.run_calibrate(folder)
            calibration = json.loads((Path(folder) / 'calibration.json').read_text())
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ['calibration.json'])
        (batch, path), = state['saved']
        self.assertEqual(path, 'activations.pt')
        self.assertEqual((len(batch), {len(row) for row in batch}), (28, {3}))
        self.assertEqual({len(t) for row in batch for t in row}, {42})
        self.assertEqual((len(calibration['prompts']), calibration['lengths']), (6, [7] * 6))
        llm, = state['llm']
        self.assertEqual((llm['model'], llm['enforce_eager'], llm['kv_cache_memory_bytes'], llm['max_model_len']), ('/models/nemochonk', True, 2**30, 4096))
        self.assertEqual(state['sampling'], [dict(temperature=0, max_tokens=1)])
        self.assertEqual(state['multiprocessing'], '0')
        self.assertIn('[7, 7, 7, 7, 7, 7] 28 [(42, 4), (42, 4), (42, 4)]', stdout)
        self.assertEqual(experts.apply.__name__, 'record')              # the hook wraps the original apply

    def test_calibrate_rejects_an_unexpected_layer_count(self):
        with support.scratch() as folder:
            with self.assertRaises(AssertionError):
                self.run_calibrate(folder, calls=27)
            self.assertEqual(list(Path(folder).iterdir()), [])


class PackagingTests(unittest.TestCase):
    GPU_ONLY = {'audit_gpu.py': {'torch', 'safetensors', 'humming'}, 'calibrate.py': {'torch', 'vllm'}}

    def imports(self, path):
        tree = ast.parse(path.read_text(), str(path))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {alias.name.split('.')[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                found.add(node.module.split('.')[0])
        return found

    def test_package_imports_only_the_standard_library(self):
        stdlib = set(sys.stdlib_module_names)
        for path in sorted(PACKAGE.glob('*.py')):
            with self.subTest(module=path.name):
                third_party = self.imports(path) - stdlib - {'spark_profiler'}
                self.assertEqual(third_party, self.GPU_ONLY.get(path.name, set()))

    def test_tests_import_only_the_standard_library(self):
        stdlib = set(sys.stdlib_module_names)
        for path in sorted((support.ROOT / 'tests').glob('*.py')):
            with self.subTest(module=path.name):
                self.assertEqual(self.imports(path) - stdlib - {'spark_profiler', 'support'}, set())

    def test_gpu_scripts_are_never_imported_by_the_cli(self):
        for path in sorted(PACKAGE.glob('*.py')):
            if path.name in self.GPU_ONLY:
                compile(path.read_text(), str(path), 'exec')            # syntax only: they need CUDA, vLLM and humming to run
                continue
            source = path.read_text()
            self.assertIsNone(re.search(r'import\s+(audit_gpu|calibrate)\b|from\s+\.\s*import[^\n]*\b(audit_gpu|calibrate)\b', source), path.name)
        code = 'import sys, spark_profiler.cli; print(sorted(m for m in ("torch", "vllm", "humming", "safetensors", "numpy") if m in sys.modules))'
        done = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, cwd=support.ROOT, timeout=60)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, '[]'), done.stderr)

    def test_pyproject_declares_no_dependencies(self):
        text = (support.ROOT / 'pyproject.toml').read_text()
        self.assertRegex(text, r'(?m)^dependencies\s*=\s*\[\s*\]\s*$')
        self.assertRegex(text, r'(?m)^requires-python\s*=\s*">=3\.10"')
        self.assertIn('spark-prof = "spark_profiler.cli:main"', text)
        self.assertIn('spark_profiler = ["dashboard.html"]', text)
        self.assertNotIn('optional-dependencies', text)

    def test_launcher_script_points_at_the_cli(self):
        launcher = support.ROOT / 'spark-prof'
        self.assertTrue(launcher.is_file())
        self.assertIn('spark_profiler', launcher.read_text())


if __name__ == '__main__':
    unittest.main()
