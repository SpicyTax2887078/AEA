from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from aea.config import load_config
from aea.data.dataset import load_dataset
from aea.data.envi import read_envi
from aea.data.mat import read_mat
from aea.eval.leakage_check import verify_split


class DataTests(unittest.TestCase):
    def test_envi_multiline_bsq_and_big_endian_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = np.arange(24,dtype=np.float32).reshape(3,4,2)
            (root/"scene.bsq").write_bytes(b"HEAD"+expected.transpose(2,0,1).astype(">f4").tobytes())
            (root/"scene.hdr").write_text("ENVI\nsamples=4\nlines=3\nbands=2\ninterleave=bsq\n"
                                         "header offset=4\ndata type=4\nbyte order=1\n"
                                         "wavelength units=Micrometers\nwavelength={0.45,\n 0.77}\n")
            raster,wave = read_envi(root/"scene.bsq")
            np.testing.assert_array_equal(raster,expected)
            np.testing.assert_allclose(wave,[450,770])
            (root/"labels.bsq").write_bytes(np.arange(12,dtype=">u2").tobytes())
            (root/"labels.hdr").write_text("ENVI\nsamples=4\nlines=3\nbands=1\n"
                                          "data type=12\ninterleave=bsq\nbyte order=1\n")
            raster,_ = read_envi(root/"labels.bsq",labels=True)
            np.testing.assert_array_equal(raster,np.arange(12).reshape(3,4))

    def test_mat_fixtures_for_paviau_and_salinas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("PaviaU","Salinas_corrected"):
                cube,gt = np.ones((7,10,6)),np.ones((7,10),dtype=int)
                savemat(root/f"{name}.mat",{name:cube,"metadata":np.zeros((2,2))})
                savemat(root/f"{name}_gt.mat",{"unfamiliar_label_key":gt})
                loaded, labels = read_mat(root/f"{name}.mat",root/f"{name}_gt.mat")
                self.assertEqual(loaded.shape,(7,10,6))
                np.testing.assert_array_equal(gt,labels)

    def test_spatial_split_no_pixel_overlap_and_no_nan(self):
        cfg=load_config("configs/smoke.yaml")
        data=load_dataset(cfg.data,cfg.seed)
        verify_split(data)
        self.assertTrue(np.isfinite(data.scene.cube).all())
        train=set(np.concatenate([data.scene.regions[i].indices for i in data.training_ids]))
        test=set(np.concatenate([data.scene.regions[i].indices for i in data.test]))
        self.assertTrue(train.isdisjoint(test))
        self.assertTrue(set(cfg.data.known_classes).isdisjoint(cfg.data.unknown_classes))

    def test_yaml_inheritance_and_ablations(self):
        cfg=load_config("configs/honghu_smoke.yaml","configs/ablations/no_lmm.yaml")
        self.assertEqual(len(cfg.data.known_classes),12)
        self.assertEqual(len(cfg.data.unknown_classes),10)
        self.assertFalse(cfg.agent.use_lmm)

    def test_12_10_envi_profile_runs_small_fixture(self):
        from aea.eval.evaluate import execute_run

        cfg = load_config("configs/honghu_smoke.yaml")
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            yy,xx = np.indices((24,88))
            labels = ((xx//2+3*(yy//2))%22+1).astype("u2")
            rng = np.random.default_rng(73)
            wave = np.linspace(420,980,16)
            scale = (labels.astype(float)[...,None]+1)/24
            cube = (.18+.12*np.sin(wave/80+scale*7)+rng.normal(0,.005,(*labels.shape,len(wave)))).astype("<f4")
            (root/"synthetic.bsq").write_bytes(cube.transpose(2,0,1).tobytes())
            (root/"synthetic_gt.bsq").write_bytes(labels.astype("<u2").tobytes())
            raster = "ENVI\nlines = 24\nsamples = 88\ninterleave = bsq\nbyte order = 0\n"
            (root/"synthetic.hdr").write_text(raster+"bands=16\ndata type=4\nwavelength={"+
                                             ",".join(map(str,wave))+"}\n")
            (root/"synthetic_gt.hdr").write_text(raster+"bands=1\ndata type=12\n")
            cfg.data = replace(cfg.data,root=path,cube="synthetic.bsq",gt="synthetic_gt.bsq",region_size=2,
                               block_size=4,labeled_per_class=3,max_pool=30)
            cfg.model = replace(cfg.model,encoder="pca",device="cpu")
            cfg.lmm = replace(cfg.lmm,backend="mock")
            cfg.agent = replace(cfg.agent,max_steps=6,budget=2)
            for method in ("agcd","aea"):
                metrics, summary = execute_run(cfg,root/method,method)
                self.assertEqual(metrics["k_true"],10)
                self.assertLessEqual(summary["expert_cost"],2.)
