import math, json, pytest
from solarwind.infrastructure.viz.cross_section import (
    contour, radiation_belts, plasma_sheet, cusps, solar_wind_arrows, regime_at,
    field_lines_2d, build_cross_section, PLANES)
from solarwind.domain.models.fields import subsolar_magnetopause_re
from solarwind.domain.models.external import bow_shock_subsolar_re

@pytest.mark.parametrize("plane", ["xz", "xy"])
def test_contours_subsolar_and_bow_shock_outside(plane):
    mp = contour(plane, 2.0, 0.0, kind="magnetopause")
    bs = contour(plane, 2.0, 0.0, kind="bow_shock")
    assert mp["x"][0] == pytest.approx(subsolar_magnetopause_re(2.0, 0.0), abs=1e-4)
    assert bs["x"][0] == pytest.approx(bow_shock_subsolar_re(2.0, 0.0), abs=1e-4)
    axis = "z" if plane == "xz" else "y"
    assert len(mp["x"]) == len(mp[axis]) == 72
    # bow shock outside magnetopause at every angle (radial distance)
    for i in range(72):
        assert math.hypot(bs["x"][i], bs[axis][i]) > math.hypot(mp["x"][i], mp[axis][i])
    earth = contour(plane, 2.0, 0.0, kind="earth")
    assert max(math.hypot(x, y) for x, y in zip(earth["x"], earth[axis])) == pytest.approx(1.0, abs=1e-3)

def test_yz_terminator_circle():
    mp = contour("yz", 2.0, 0.0, kind="magnetopause")
    assert set(mp) == {"y", "z"} and len(mp["y"]) == len(mp["z"]) == 72
    # rho = sqrt(y^2+z^2) constant = Shue radius at theta=pi/2
    assert all(math.hypot(y, z) == pytest.approx(math.hypot(mp["y"][0], mp["z"][0]), abs=1e-3) for y, z in zip(mp["y"], mp["z"]))
    bs = contour("yz", 2.0, 0.0, kind="bow_shock")
    assert all(math.hypot(y, z) > math.hypot(mp["y"][0], mp["z"][0]) for y, z in zip(bs["y"], bs["z"]))

def test_invalid_plane_and_pressure():
    with pytest.raises(ValueError): contour("qq", 2.0, 0.0)
    with pytest.raises(ValueError): contour("xz", 0.0, 0.0)
    with pytest.raises(ValueError): build_cross_section("qq")

@pytest.mark.parametrize("plane", PLANES)
def test_belts_plasma_sheet_cusps_arrows(plane):
    belts = radiation_belts(plane)
    assert [b["radius_re"] for b in belts] == [1.5, 2.5, 3.5, 4.5]
    sheet, neutral = plasma_sheet(plane)
    assert sheet["x_min"] < sheet["x_max"] < 0 and sheet["half_thickness_re"] > 0
    assert neutral["x"] == [-20.0, -8.0] and all(v == 0.0 for v in neutral[("z" if plane=="xz" else "y")])
    cs = cusps(plane, 2.0, 0.0)
    assert len(cs) == 2 and cs[0]["label"] != cs[1]["label"]
    assert cs[0]["x"] == pytest.approx(cs[1]["x"])
    arrows = solar_wind_arrows(plane)
    assert arrows and all(a["start"]["x"] > a["end"]["x"] for a in arrows)

@pytest.mark.parametrize("plane", PLANES)
def test_field_lines_in_plane_and_nonempty(plane):
    lines = field_lines_2d(plane, imf=(0.0, 0.0, 0.0), p_dyn=2.0, n_lines=4)
    assert lines and all(len(l["x"]) >= 2 for l in lines)
    assert set(lines[0].keys()) == {"x", "z" if plane == "xz" else "y"}
    # trace stays finite / bounded
    assert all(math.isfinite(v) for l in lines for v in l["x"] + l[("z" if plane=="xz" else "y")])

def test_regime_at(plane="xz"):
    assert regime_at(0.5, 0.0, plane, 2.0, 0.0) == "inside_earth"
    assert regime_at(5.0, 0.0, plane, 2.0, 0.0) == "magnetosphere"
    assert regime_at(20.0, 0.0, plane, 2.0, 0.0) == "solar_wind"  # outside bow shock
    assert regime_at(-15.0, 0.0, "xz", 2.0, 0.0) in ("magnetosphere", "magnetotail_or_sheath")

@pytest.mark.parametrize("plane", PLANES)
def test_build_cross_section_json_and_keys(plane):
    d = build_cross_section(plane, p_dyn=2.0, bz_nt=0.0)
    json.dumps(d)  # serialisable
    for k in ("earth","magnetopause","bow_shock","radiation_belts","plasma_sheet","neutral_sheet","cusps","solar_wind_arrows","field_lines","regimes"):
        assert k in d
    assert d["r_mp_re"] == pytest.approx(subsolar_magnetopause_re(2.0, 0.0), abs=1e-4)
    assert d["field_lines"] and d["cusps"]

def test_scene_builder_slices_match_viz_contours():
    """scene_builder delegates to the same shared polar helpers as viz."""
    from solarwind.application.scene_builder import slice_plane as scene_slice, slice_yz as scene_yz
    from solarwind.infrastructure.viz.cross_section import slice_plane as viz_slice, slice_yz as viz_yz
    for plane, fn in (("xz", scene_slice), ("xy", scene_slice)):
        typed = fn(plane, 2.0, 0.0)
        plain = viz_slice(plane, 2.0, 0.0)
        assert [round(v,4) for v in typed.magnetopause.x] == plain["magnetopause"]["x"]
        assert [round(v,4) for v in typed.bow_shock.second] == plain["bow_shock"][("z" if plane == "xz" else "y")]
    typed = scene_yz(2.0, 0.0); plain = viz_yz(2.0, 0.0)
    assert [round(v,4) for v in typed.magnetopause.x] == plain["magnetopause"]["y"]
    assert [round(v,4) for v in typed.earth.second] == plain["earth"]["z"]

def test_build_slice_and_dict_are_single_assembly():
    """build_slice / slice_contours_dict are the one place Slice format lives."""
    from solarwind.domain.models.external import build_slice, slice_contours_dict
    for plane in ("xz", "xy", "yz"):
        typed = build_slice(plane, 2.0, -5.0, n=16)
        plain = slice_contours_dict(plane, 2.0, -5.0, n=16)
        assert typed.p_dyn_npa == 2.0 and typed.bz_gsm_nt == -5.0
        for kind in ("magnetopause", "bow_shock", "earth"):
            c = getattr(typed, kind)
            if plane == "yz":
                assert [round(v, 4) for v in c.x] == plain[kind]["y"]
                assert [round(v, 4) for v in c.second] == plain[kind]["z"]
            else:
                assert [round(v, 4) for v in c.x] == plain[kind]["x"]
                assert [round(v, 4) for v in c.second] == plain[kind]["z" if plane == "xz" else "y"]
    with pytest.raises(ValueError): build_slice("qq", 2.0, 0.0)
    with pytest.raises(ValueError): slice_contours_dict("xz", 0.0, 0.0)
