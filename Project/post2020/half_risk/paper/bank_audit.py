"""Compare numeric SB2 policy weights independently of archive names/metadata."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
RECHECK = HERE.parents[2]/"paper_reproduction"/"recheck"
sys.path.insert(0,str(RECHECK))
from compare_baselines import candidate_files


def weights_digest(path):
    digest = hashlib.sha256()
    actor_digest = hashlib.sha256()
    with ZipFile(path) as archive, np.load(io.BytesIO(archive.read("parameters"))) as data:
        for name in sorted(data.files):
            arr = data[name]
            header = repr((name,arr.shape,arr.dtype.str)).encode("utf-8")
            payload = arr.tobytes()
            digest.update(header)
            digest.update(payload)
            if name.startswith("model/pi"):
                actor_digest.update(header)
                actor_digest.update(payload)
    return digest.hexdigest(),actor_digest.hexdigest()


def main():
    names = ["author_results_tf154_cpu_repeat","author_results"]
    known, wrappers, records = {}, {}, {}
    configs = []
    for name in names:
        hashes = {}
        date_keys = []
        for run in range(1,6):
            bank = RECHECK/name/("run_%02d"%run)
            config = json.loads((bank/"config.json").read_text())
            wrappers[name] = config.pop("adapter_sha256")
            configs.append(config)
            for fold in range(1,19):
                record = json.loads((bank/("fold_%02d"%fold)/"fold.json").read_text())
                date_keys.append([record[k] for k in ("iteration","train_dates","validation_dates","trade_dates","turbulence_threshold")])
                for method, checkpoint in candidate_files(bank,record).items():
                    hashes["%02d/%02d/%s"%(run,fold,method)] = weights_digest(checkpoint)
        known[name] = hashes
        records[name] = date_keys
    assert all(c==configs[0] for c in configs)
    a,b = (known[n] for n in names)
    assert records[names[0]]==records[names[1]]
    for kind in range(2):
        first = {v[kind] for v in a.values()}
        second = {v[kind] for v in b.values()}
        assert len(a)==len(b)==len(first)==len(second)==270
        assert not first & second
    report = dict(bank_names=names,all_90_training_validation_trade_ranges_and_thresholds_match=True,
                  shared_metadata=configs[0],wrapper_hashes=wrappers,numeric_weights_per_bank=270,
                  duplicate_numeric_weight_sets_between_banks=0,duplicate_actor_weight_sets_between_banks=0,
                  fingerprint_order=["all_parameters","actor_only"],parameter_sha256=known)
    (HERE/"bank_independence.json").write_text(json.dumps(report,indent=2))
    print("270 of 270 numeric parameter fingerprints in each bank are distinct, with zero overlap.")


if __name__ == "__main__":
    main()
