"""Data pipeline, causal scaling and matched-evidence checks."""
import csv
import unittest
import tempfile
from pathlib import Path
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
import numpy as np
from hefs.real_benchmark import load_dataset, run_one, MODES

@unittest.skipUnless(find_spec('sklearn') is not None, 'optional realdata dependency absent')
class RealDataTests(unittest.TestCase):
    def test_digits_reproducibility_and_bootstrap_scaling(self):
        a=load_dataset('digits_3_8',42);b=load_dataset('digits_3_8',42);c=load_dataset('digits_3_8',1)
        self.assertEqual(a[0].shape,(357,16));self.assertEqual(a[3],142)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);self.assertEqual(a[-1]['stream_sha256'],b[-1]['stream_sha256'])
        self.assertNotEqual(a[-1]['stream_sha256'],c[-1]['stream_sha256']);self.assertEqual(a[-1]['source_sha256'],c[-1]['source_sha256'])
        self.assertTrue(((a[0]>=0)&(a[0]<=1)).all())
    def test_wisconsin_labels_and_fixed_columns(self):
        X,y,ids,w,info=load_dataset('wisconsin',42)
        self.assertEqual(X.shape,(569,10));self.assertEqual(w,227);self.assertEqual(y.sum(),212);self.assertEqual(len(set(ids)),569)
        self.assertEqual(info['positive_class'],'malignant')
    def test_matched_evidence_and_native_control(self):
        data=load_dataset('digits_3_8',42)
        rows=[run_one(data,'reliable',mode,42)[0] for mode in MODES]
        self.assertEqual(len({tuple(r[k] for k in ('request_hash','response_hash','reference_hash')) for r in rows}),1)
        self.assertEqual(rows[1]['updates'],0);self.assertEqual(rows[0]['updates'],rows[0]['resolved'])
        self.assertTrue(all(r['resolved']==r['updates']+r['rejected'] for r in rows))

class LisbonContractTests(unittest.TestCase):
    def test_lags_precede_missing_row_removal_and_threshold_uses_bootstrap_only(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'toy_grid.csv';start=datetime(2023,1,1,tzinfo=timezone.utc)
            fields=['block_start_utc','energy_mwh','heating_degree_hours_18','cooling_degree_hours_22','humidity_pct','radiation_w_m2']
            def write(future_shift):
                with path.open('w',newline='') as f:
                    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
                    for i in range(240):
                        wr.writerow(dict(block_start_utc=(start+timedelta(hours=6*i)).isoformat(),energy_mwh='' if i==40 else (10 if i%2 else 1)+(future_shift if i>=120 and i%2 else 0),heating_degree_hours_18=i%10,cooling_degree_hours_22=0,humidity_pct=30+i%50,radiation_w_m2=i%20))
            write(0);a=load_dataset('lisbon_cp1000',42,path);write(100);b=load_dataset('lisbon_cp1000',42,path)
            self.assertEqual(a[3],118);self.assertEqual(a[-1]['energy_threshold_mwh'],b[-1]['energy_threshold_mwh']);np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1][:a[3]],b[1][:b[3]])
            self.assertIn((start+timedelta(hours=6*41)).isoformat(),a[2]);self.assertNotIn((start+timedelta(hours=6*40)).isoformat(),a[2])

if __name__=='__main__':unittest.main()
