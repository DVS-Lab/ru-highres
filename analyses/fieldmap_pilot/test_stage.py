"""No study data or installed FSL needed."""

import json

import nibabel as nib
import numpy as np
import pytest

import stage
import verify


def image(path, data, meta, slope=1.0, intercept=0.0):
    path.parent.mkdir(exist_ok=True, parents=True)
    img = nib.Nifti1Image(data, np.diag([3, 3, 3, 1]))
    img.header.set_slope_inter(slope, intercept)
    nib.save(img, path)
    stage.write_json(stage.sidecar(path), meta)


@pytest.fixture
def case(tmp_path, monkeypatch):
    bids = tmp_path / "bids"
    sub = "sub-test"
    target = tmp_path / "pilot"
    mag = bids / "sourcedata" / sub / "fmap" / f"{sub}_magnitude2.nii.gz"
    phase = mag.with_name(f"{sub}_phasediff.nii.gz")
    data = np.arange(4096, dtype=np.int16).reshape(16, 16, 16)
    image(mag, data, {"Manufacturer": "Siemens", "ImageType": ["M"], "EchoTime": 0.00765})
    image(
        phase,
        data,
        {"Manufacturer": "Siemens", "ImageType": ["P"], "EchoTime1": 0.00519, "EchoTime2": 0.00765},
        2,
        -4096,
    )
    image(bids / sub / "anat" / f"{sub}_T1w.nii.gz", data, {})
    for task in (*stage.TASKS, "card"):
        for run in ("01", "02"):
            stem = f"{sub}_task-{task}_run-{run}"
            folder = bids / sub / "func"
            image(
                folder / (stem + "_bold.nii.gz"),
                data,
                {"TaskName": task, "PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.0438149},
            )
            (folder / (stem + "_events.tsv")).write_text("onset\tduration\n0\t1\n")
    stage.write_json(bids / "events.json", {})
    monkeypatch.setenv("FSLDIR", str(tmp_path))
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc/fslversion").write_text("test")

    def fake_tool(cmd, *, cwd, env, check):
        assert check and env["FSLOUTPUTTYPE"] == "NIFTI_GZ"
        if cmd[0].name == "fslmaths":
            nib.save(nib.load(mag), cwd / "tight.nii.gz")
        elif cmd[0].name == "fsl_prepare_fieldmap":
            assert cmd[1:] == ["SIEMENS", "codes", "tight", "rad_s", "2.46"]
            assert np.array_equal(nib.load(cwd / "codes.nii.gz").get_fdata(), data)
            rads = nib.Nifti1Image((data * (2 * np.pi)).astype("f4"), nib.load(mag).affine)
            nib.save(rads, cwd / "rad_s.nii.gz")
        else:
            assert cmd[0].name == "bet"

    monkeypatch.setattr(stage.subprocess, "run", fake_tool)
    return bids, sub, target, phase, mag


def test_stages_only_guessing_pair(case):
    bids, sub, target, _, _ = case
    stage.stage(bids, sub, target, tasks=("card",))
    out = target / "input" / sub
    targets = {f"bids::{sub}/func/{sub}_task-card_run-{i:02}_bold.nii.gz" for i in (1, 2)}
    meta = json.loads((out / "fmap" / f"{sub}_fieldmap.json").read_text())
    assert set(meta["IntendedFor"]) == targets
    assert len(list(out.glob("func/*bold.nii.gz"))) == 2
    for f in out.glob("func/*bold.json"):
        assert json.loads(f.read_text())["B0FieldSource"] == stage.FIELD_ID


def test_stages_only_reward_runs_and_preserves_raw(case):
    bids, sub, target, phase, mag = case
    stage.stage(bids, sub, target)
    out = target / "input" / sub
    field = out / "fmap" / f"{sub}_fieldmap.nii.gz"
    meta = json.loads(stage.sidecar(field).read_text())
    assert meta["Units"] == "Hz"
    np.testing.assert_allclose(nib.load(field).get_fdata(), nib.load(mag).get_fdata(), rtol=1e-6)
    assert not list(out.glob("func/*_task-card*"))
    assert not list(out.glob("fmap/*magnitude1*"))
    assert len(meta["IntendedFor"]) == 4
    for link in meta["IntendedFor"]:
        file = link.removeprefix("bids::")
        assert (target / "input" / file).is_file()
        assert (
            json.loads(stage.sidecar(target / "input" / file).read_text())["B0FieldSource"]
            == meta["B0FieldIdentifier"]
        )
        assert "B0FieldSource" not in json.loads(stage.sidecar(bids / file).read_text())
    assert nib.load(phase).dataobj.slope == 2
    with pytest.raises(ValueError, match="replace"):
        stage.stage(bids, sub, target)


@pytest.mark.parametrize("failure", ["echo", "calibration", "assignment", "readout"])
def test_reject_unverified_inputs(case, failure):
    bids, sub, target, phase, mag = case
    if failure == "echo":
        f = stage.sidecar(mag)
        stage.write_json(f, dict(json.loads(f.read_text()), EchoTime=0.00519))
    elif failure == "calibration":
        image(
            phase, np.zeros((16, 16, 16), dtype="i2"), json.loads(stage.sidecar(phase).read_text())
        )
    else:
        f = next((bids / sub / "func").glob("*affective*bold.json"))
        update = {"B0FieldSource": "other"} if failure == "assignment" else {"TotalReadoutTime": 1}
        stage.write_json(f, dict(json.loads(f.read_text()), **update))
    with pytest.raises(ValueError):
        stage.stage(bids, sub, target)
    assert not target.exists()


def test_provenance_matches_the_specific_field(tmp_path):
    record = tmp_path / "report.rst"
    record.write_text(
        "* fieldmap : /work/reg/test_fmapid-greLong_desc-coeff_fieldmaprec.nii.gz\n"
        "* pe_dir : j-\n* ro_time : 0.0438149\n* out_file : /work/processed.nii.gz\n"
    )
    verify.resampling(record, "greLong", 0.0438149)
    with pytest.raises(ValueError):
        verify.resampling(record, "gre", 0.0438149)
    with pytest.raises(ValueError):
        verify.resampling(record, "greLong", 0.043)


def test_series_integrity_including_last_volume(tmp_path):
    path = tmp_path / "series.nii.gz"
    data = np.arange(48, dtype="f4").reshape(2, 3, 4, 2)
    img = nib.Nifti1Image(data, np.eye(4))
    img.header.set_zooms((1, 1, 1, 2))
    nib.save(img, path)
    verify.integrity(path, 2)
    with pytest.raises(ValueError, match="volume count"):
        verify.integrity(path, 3)
    data[..., -1] = np.nan
    nib.save(img, path)
    with pytest.raises(ValueError, match="Nonfinite"):
        verify.integrity(path, 2)
