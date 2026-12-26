import runpy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

mod = runpy.run_path(str(Path(__file__).with_name('vdb-cpu')))
g = mod['activate'].__globals__


class TestSlice(unittest.TestCase):
    def check(self, exists=False, **changes):
        props = dict(LoadState='loaded', ActiveState='inactive', FragmentPath='',
                     DropInPaths='', Transient='no')
        props.update(changes)
        output = '\n'.join(f'{k}={v}' for k, v in props.items() if v is not None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if exists:
                (root/g['DB']).mkdir()
            with patch.dict(g, CG=root, run=lambda *args: output):
                g['check_slice'](g['DB'])

    def test_implicit_or_missing(self):
        self.check()
        self.check(LoadState='not-found')

    def test_existing_or_ambiguous(self):
        for case in [dict(exists=True), dict(ActiveState='active'), dict(Transient='yes'),
                     dict(FragmentPath='/etc/systemd/system/vdbbench.slice'),
                     dict(DropInPaths='/run/systemd/system/vdbbench.slice.d/override.conf'),
                     dict(LoadState='masked'), dict(ActiveState=None)]:
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                self.check(**case)


class TestPartition(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.db = root / g['DB']
        self.db.mkdir()
        self.part = self.db/'cpuset.cpus.partition'
        self.part.write_text('member')
        (root/'cpuset.cpus.effective').write_text('0-63')
        (self.db/'cgroup.events').write_text('populated 0')
        (self.db/'cpuset.cpus').write_text('0-15,32-47')
        (self.db/'cpuset.cpus.effective').write_text('0-15,32-47')
        ctx = patch.dict(g, CG=root, topology=lambda: None)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.groups = g['plan']()

    def test_masks(self):
        db = g['cpus'](self.groups[g['DB']])
        self.assertEqual(len(db), 32)
        self.assertEqual(g['shared'](self.groups), g['cpus']('16-31,48-63'))
        self.assertEqual({i ^ 32 for i in db}, db)

    def test_failed_audit_reverts(self):
        with self.assertRaisesRegex(RuntimeError, '根分区有效'):
            g['activate'](self.groups)
        self.assertEqual(g['read'](self.part), 'member')

    def test_activate_verify_release(self):
        audit = g['audit']
        def transition(groups):
            (g['CG']/'cpuset.cpus.effective').write_text('16-31,48-63')
            audit(groups)
        with patch.dict(g, audit=transition):
            g['activate'](self.groups)
        self.assertEqual(g['read'](self.part), 'root')
        (self.db/'cgroup.events').write_text('populated 1')
        with self.assertRaises(RuntimeError):
            g['release'](self.groups)
        (self.db/'cgroup.events').write_text('populated 0')
        g['release'](self.groups)
        self.assertEqual(g['read'](self.part), 'member')

    def test_auto_avoids_pinned_siblings_and_restores_plan(self):
        scope = g['CG']/'system.slice'/'docker-c5c91a9ae460.scope'
        scope.mkdir(parents=True)
        (scope/'cpuset.cpus').write_text('0-15')
        groups = g['choose']()
        self.assertEqual(groups, g['plan']('16-31'))
        g['conflicts'](groups)
        with patch.dict(g, UNITS=g['CG']):
            for name, body in g['units'](groups).items():
                (scope/name).write_text(body)
            with patch.dict(g, UNITS=scope):
                self.assertEqual(g['installed'](), groups)
        (scope/'cpuset.cpus').write_text('0-16')
        with self.assertRaisesRegex(RuntimeError, '仅有 15'):
            g['choose']()

    def test_scattered_mask(self):
        (g['CG']/'system.slice').mkdir()
        (g['CG']/'system.slice'/'cpuset.cpus').write_text('32,48,63')
        groups = g['choose']()
        g['conflicts'](groups)
        self.assertFalse(g['cpus'](groups[g['DB']]) & {0, 16, 31, 32, 48, 63})
        self.assertEqual(len(g['cpus'](groups[g['DB']])), 32)
        pin = runpy.run_path(str(Path(__file__).with_name('pin')))
        with patch.dict(os.environ, VDB_DB_CORES='12'), patch.object(Path, 'read_text', return_value=groups[g['DB']]):
            layout = pin['layout']()
        self.assertEqual(len(layout['db']), 24)
        self.assertEqual(len(layout['client']), 8)
        self.assertEqual(set(layout['db'] + layout['client']), g['cpus'](groups[g['DB']]))

    def test_full_core_pairs(self):
        pin = runpy.run_path(str(Path(__file__).with_name('pin')))
        for d in (8, 9, 10, 11, 12):
            with patch.dict(os.environ, VDB_DB_CORES=str(d)), patch.object(Path, 'read_text', return_value='0-15,32-47'):
                cfg = pin['layout']()
                self.assertEqual(cfg['db'], list(range(d)) + list(range(32,32+d)))
                self.assertEqual(cfg['client'], list(range(d,16)) + list(range(32+d,48)))
        with patch.dict(os.environ, VDB_DB_CORES='16'):
            with self.assertRaises(SystemExit):
                pin['layout']()

    def test_conflict(self):
        other = g['CG']/'other.slice'
        other.mkdir()
        (other/'cpuset.cpus').write_text('0-3')
        with self.assertRaisesRegex(RuntimeError, '显式'):
            g['activate'](self.groups)


if __name__ == '__main__':
    unittest.main()
