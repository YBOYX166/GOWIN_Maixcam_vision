"""Read-only MIX42 tests. Only signed project sources are read.

python -s -B -X utf8 verification/v19_verify/test_mix42_source.py
The prospective project lives in a dictionary. Never stage, run PDS or write
evidence here. No new host, gate, tool discovery or hardware is required.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bank42_source as bank
import board19_mix42_stage as design
import mix42_source as mix


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = design.run_path("mix42_20990101_000000_000000_s1")
        cls.maps = design.parents()
        cls.before = list(map(mix.digest, cls.maps))
        cls.files, cls.manifest = design.source(cls.project)

    def test_both_orders(self):
        base, tx, dim = self.maps
        result = mix.transform(base, tx, dim, design.tx)
        self.assertEqual(mix.digest(result), mix.TRIAL_SOURCE)
        self.assertEqual(mix.hashes(result)[mix.QUEUE], bank.CANDIDATE)
        self.assertEqual(list(map(mix.digest, self.maps)), self.before)
        self.assertEqual(set(result), set(tx))
        self.assertEqual({k for k in result if result[k] != tx[k]}, set(mix.CHANGED))
        self.assertEqual(result[mix.ENGINE], design.tx.engine(dim[mix.ENGINE], base[mix.CORE]))
        self.assertEqual(result[mix.INIT], dim[mix.INIT])
        self.assertEqual(result[mix.BRIDGE], tx[mix.BRIDGE])
        self.assertEqual(len(result), 66)
        self.assertEqual(sum(k.endswith(".v") for k in result), 61)

    def test_wrong_tx_or_camera_order(self):
        common, tx, dim = self.maps
        for args in ((common, dim, tx), (common, tx, common), (tx, tx, dim),
                     (common, mix.transform(*self.maps, design.tx), dim)):
            with self.assertRaises(ValueError):
                mix.transform(*args, design.tx)

    def test_mutants(self):
        for i, name in ((0, mix.CORE), (1, mix.QUEUE), (1, mix.BRIDGE),
                        (2, mix.ENGINE), (2, mix.INIT), (2, mix.PROFILE)):
            with self.subTest(parent=i, unit=name):
                altered = list(self.maps)
                altered[i] = dict(altered[i])
                altered[i][name] += b"\n"
                with self.assertRaises(ValueError):
                    mix.transform(*altered, design.tx)
        other = dict(self.maps[1])
        del other[mix.QUEUE]
        with self.assertRaises(ValueError):
            mix.transform(self.maps[0], other, self.maps[2], design.tx)

    def test_independent_reconstruction(self):
        api = SimpleNamespace(ADDED=mix.ADDED, REMOVED=mix.REMOVED, ENGINE=mix.ENGINE,
                              CORE=mix.CORE, BRIDGE=mix.BRIDGE, bridge=design.tx.bridge,
                              engine=lambda body, old: design.tx.engine(body, old)+b" ")
        with self.assertRaisesRegex(ValueError, "paths disagree"):
            mix.transform(*self.maps, api)
        with self.assertRaisesRegex(ValueError, "unique exposure"):
            mix._meter(self.maps[1][mix.ENGINE]+mix.METER)

    def test_metadata_scope(self):
        meta = self.manifest
        self.assertTrue(all(meta[k] == v for k, v in design.WIRE.items()))
        self.assertEqual((meta["parent"], meta["camera_parent"], meta["common_parent"]),
                         (design.OSR3_RUN, design.DIM42_RUN, design.BASE))
        self.assertEqual((meta["parent_receipt"], meta["camera_receipt"]),
                         (design.OSR3_RECEIPT, design.DIM42_RECEIPT))
        self.assertEqual(meta["rollback_sha"], design.OSR3_IMAGE)
        self.assertEqual(meta["toolchain"], design.TOOLCHAIN)
        self.assertEqual(meta["firmware"], "OSR3_DIM42")
        self.assertEqual(meta["gain_q4"], [248, 372])
        self.assertTrue(meta["guard42"] and meta["dim42"] and meta["bank42"])
        self.assertIsNone(meta["external_pass"])
        self.assertFalse(meta["programmed"])
        self.assertEqual(meta["hdl"], mix.hashes(self.files))
        scripts = meta["sources"]
        self.assertEqual({k for k in scripts if "mix42" in k},
                         {"board19_mix42_stage.py", "mix42_source.py", "route_mix42.ps1"})
        self.assertNotIn("board19_mix42_gate.py", scripts)
        self.assertTrue(all(len(v) == 64 for v in scripts.values()))
        with self.assertRaisesRegex(ValueError, "tool digest"):
            design.source(self.project, "a"*64)

    def test_relocation(self):
        profile = self.files[mix.PROFILE]
        old = self.maps[0][mix.PROFILE]
        self.assertEqual(design._move_profile(profile, self.project, design.PARENT), old)
        self.assertEqual(profile.count((self.project/"src").as_posix().encode()), 2)
        with self.assertRaises(ValueError):
            design._move_profile(old+old, design.PARENT, self.project)
        with self.assertRaises(ValueError):
            design._move_profile(profile, self.project, self.project)
        self.assertEqual({k for k in self.files if self.files[k] != self.maps[1][k]},
                         {mix.PROFILE, mix.ENGINE, mix.INIT})

    def test_paths_and_no_overwrite(self):
        bad = ("../"+self.project.name, design.OSR3_RUN, design.DIM42_RUN, design.BASE,
               self.project.name.upper(), self.project.name[:-1]+"2", self.project.name+"\n")
        for name in bad:
            with self.assertRaises(ValueError):
                design.run_path(name)
        with self.assertRaises(ValueError):
            design.folder(self.project, "../src")
        for seed in (True, 2, 0, 1.0):
            with self.assertRaises(ValueError):
                design.stage(seed)
        slots = [self.project, *(design.folder(self.project, k) for k in design.KINDS)]
        self.assertEqual(len(set(slots)), len(slots))
        for occupied in slots:
            with patch.object(Path, "exists", lambda p: p == occupied), self.assertRaises(ValueError):
                design._empty(self.project)

    def test_verify_in_memory(self):
        # Real input bytes, fake destination on every read. The test never
        # calls stage(1), including for the stale and incomplete variants.
        root = self.project
        docs = {root/"tools.json": design.raw(design.DIM42/"tools.json"),
                root/"assembly.json": design.dump(self.manifest)}
        for base, content in ((root/"src", self.files), (root/design.panel.NAME, design.constraints())):
            docs.update({base/k: v for k, v in content.items()})
        resolve = Path.resolve

        def resolved(path, *args, **kw):
            if path == root or root in path.parents:
                return path
            return resolve(path, *args, **kw)

        def read(path):
            return docs[path] if root in path.parents else original(path)

        def selected(path, expected):
            blob = read(path)
            design.check(design.sha(blob) == expected, "changed evidence")
            return blob

        original = design.raw
        with (patch.object(design, "parents", return_value=self.maps),
              patch.object(design, "raw", read), patch.object(design, "pinned", selected),
              patch.object(Path, "resolve", resolved),
              patch.object(Path, "iterdir", lambda base: (p for p in docs if p.parent == base)),
              patch.object(design, "create", side_effect=AssertionError("verify wrote a file")),
              patch.object(Path, "mkdir", side_effect=AssertionError("verify created a directory"))):
            self.assertEqual(design.verify(root), self.manifest)
            bad = copy.deepcopy(self.manifest)
            bad["camera_receipt"] = design.OSR3_RECEIPT
            for target, body in ((root/"assembly.json", design.dump(bad)), (root/"tools.json", b"{}"),
                                 (root/"src"/mix.INIT, self.maps[0][mix.INIT]),
                                 (root/"src"/mix.PROFILE, self.maps[0][mix.PROFILE]),
                                 (root/design.panel.NAME/"panel.fdc", b""),
                                 (root/"src"/"unexpected.v", b"")):
                with patch.dict(docs, {target: body}), self.assertRaises(ValueError):
                    design.verify(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
