"""Three.js scene builder (no web server).

Turns an already-serialized scene dict into a Three.js-ready payload:
``data`` (trace-like objects), ``layout`` (scene/camera/axis ranges,
mirroring the layout contract) and ``objects`` (surfaces,
lines, points, NOW marker and velocity vector) plus ``build_threejs_html``
which embeds the payload in a self-contained Three.js fragment.

Axis ranges replicate the widening rules: preset
ranges are kept verbatim unless an orbit point lies outside them, in
which case the bound is moved to the extreme point +/- 45 R_E.
"""
import math, json, pathlib

def _load_local_three():
    try:
        return (pathlib.Path(__file__).parent / "static" / "three.min.js").read_text()
    except Exception:
        return ""

LOCAL_THREE_JS = _load_local_three()

__all__ = ["build_threejs_scene", "build_threejs_html"]

REGIME_COLORS = {
    "magnetosphere": "#2fd67e", "magnetotail_or_sheath": "#ff8c1a",
    "solar_wind": "#4fc3f7", "inside_earth": "#ff5a5a",
}

def _axis_range_from_orbit(orb, preset_range, margin=45.0):
    if not orb: return tuple(float(v) for v in preset_range)
    lo, hi = float(preset_range[0]), float(preset_range[1])
    xs = [float(p["gsm_re"][0]) for p in orb]
    if min(xs) < lo: lo = min(xs) - margin
    if max(xs) > hi: hi = max(xs) + margin
    return (lo, hi)

def _yz_range_from_orbit(orb, preset_yz, margin=45.0):
    if not orb: return tuple(float(v) for v in preset_yz)
    lo, hi = float(preset_yz[0]), float(preset_yz[1])
    vals = [float(p["gsm_re"][1]) for p in orb] + [float(p["gsm_re"][2]) for p in orb]
    if min(vals) < lo: lo = min(vals) - margin
    if max(vals) > hi: hi = max(vals) + margin
    return (lo, hi)

def _require_serialized_scene(scene):
    if not isinstance(scene, dict):
        raise TypeError("expected an already-serialized scene dict")
    return scene

def _orbit_customdata(p, idx):
    return [idx, p.get("regime", ""), p.get("source_tag", ""), p.get("local_n_cm3"),
            p.get("local_v_kms"), p.get("local_p_dyn_npa"), p.get("local_bz_nt"),
            p.get("lag_min"), p.get("condition_note", "")]

def _compute_ranges(scene, orb):
    """Range from the *current* orbit scene_range_re / x_range_re / yz_range_re.

    Auto starts from the preset ranges and only widens them to the orbit
    extent +/-45 (never shrinks); near/lunar/l1 start from their fixed
    bases and likewise widen to the orbit extent. Explicit l1 also uses
    the current preset as a floor, so an orbit beyond (-280, 280) widens
    further instead of clipping.
    """
    scale = (scene.get("scale") or "auto").lower()
    preset_x = scene.get("x_range_re") or (-25.0, 25.0)
    preset_yz = scene.get("yz_range_re") or (-25.0, 25.0)
    if scale in ("near", "leo"):
        x_range, yz_range = (-20.0, 20.0), (-20.0, 20.0)
    elif scale == "lunar":
        x_range, yz_range = (-75.0, 25.0), (-65.0, 65.0)
    elif scale == "l1":
        x_range = _axis_range_from_orbit(orb, (-280.0, 280.0))
        yz_range = _yz_range_from_orbit(orb, (-65.0, 65.0))
        # Never narrower than the current preset either.
        x_range = (min(x_range[0], float(preset_x[0])), max(x_range[1], float(preset_x[1])))
        yz_range = (min(yz_range[0], float(preset_yz[0])), max(yz_range[1], float(preset_yz[1])))
    elif "x_range_re" in scene:
        x_range = _axis_range_from_orbit(orb, preset_x)
        yz_range = _yz_range_from_orbit(orb, preset_yz)
    elif (scene.get("scene_range_re") or 25.0) >= 70.0:
        # No preset ranges supplied but a far scene_range: lunar base,
        # widened to the orbit extent (never shrunk).
        x_range = _axis_range_from_orbit(orb, (-75.0, 25.0))
        yz_range = _yz_range_from_orbit(orb, (-65.0, 65.0))
    else:  # auto (and any unrecognised scale): current preset, widened only
        x_range = _axis_range_from_orbit(orb, preset_x)
        yz_range = _yz_range_from_orbit(orb, preset_yz)
    # scene_range_re alone must not force a symmetric X floor: presets are
    # asymmetric (lunar (-75, 25)); the base/widening above already covers it.
    if orb:
        x_range = _axis_range_from_orbit(orb, x_range)
        yz_range = _yz_range_from_orbit(orb, yz_range)
    return x_range, yz_range

def _surface_obj(name, colour, opacity, grid):
    if not grid or len(grid) != 3 or not all(isinstance(a, (list, tuple)) and a and isinstance(a[0], (list, tuple)) and a[0] for a in grid):
        return None
    return {"name": name, "type": "surface", "layer": name, "color": colour,
            "opacity": opacity, "x": grid[0], "y": grid[1], "z": grid[2],
            "rows": len(grid[0]), "cols": len(grid[0][0]), "showlegend": name in ("magnetopause", "bow_shock")}

def _line(name, pts, color, width=2, dash="solid", layer=None, showlegend=False):
    return {"name": name, "type": "line", "layer": layer or name, "color": color,
            "width": width, "dash": dash, "points": [[float(v) for v in p] for p in pts],
            "showlegend": showlegend}

def _points(name, pts, color, size=4, layer="orbit", customdata=None):
    return {"name": name, "type": "points", "layer": layer, "color": color, "size": size,
            "points": [[float(v) for v in p] for p in pts], "customdata": customdata or []}

def _orbit_point_size(x_range, yz_range):
    """Point size inversely proportional to scene span, capped.

    ``span`` is the larger of the x and yz ranges. Size = 100/span,
    capped at 2.0 (small/near scenes) and floored at 0.3 (far scenes),
    so a fixed huge size never appears regardless of range.
    """
    try:
        spans = [abs(float(x_range[1]) - float(x_range[0])), abs(float(yz_range[1]) - float(yz_range[0]))]
    except Exception:
        spans = []
    span = max(spans) if spans else 50.0
    if span <= 0:
        return 2.0
    return max(0.3, min(2.0, 100.0 / span))

def build_threejs_scene(scene):
    scene = _require_serialized_scene(scene)
    orb = scene.get("orbit", []) or []
    ts = scene.get("timestamp_utc", "")
    x_range, yz_range = _compute_ranges(scene, orb)
    objects = []
    for name, colour, op in (("earth", "#1e64b4", 0.55), ("magnetopause", "#ff7840", 0.35), ("bow_shock", "#50c878", 0.25)):
        obj = _surface_obj(name, colour, op, scene.get(name))
        if obj: objects.append(obj)
    objects.append(_line("dipole_axis", [[0, 0, -1.5], [0, 0, 1.5]], "#ffffff", 2, "dash", "dipole"))
    meta = scene.get("field_line_meta", []); seen_open = seen_closed = False
    _open_palette = ["#ff8c1a", "#ffb347", "#ff6a00", "#ffd166"]
    _closed_palette = ["#2fd67e", "#4fc3f7", "#00e5ff", "#b388ff"]
    _open_idx = _closed_idx = 0
    for i, line in enumerate(scene.get("field_lines", [])):
        if not line or len(line) < 2:
            continue  # a <2-point trace cannot be drawn as a line
        m = meta[i] if i < len(meta) else {}
        is_open = bool(m.get("open")); show = (is_open and not seen_open) or (not is_open and not seen_closed)
        if is_open: seen_open = True; colour = _open_palette[_open_idx % len(_open_palette)]; _open_idx += 1
        else: seen_closed = True; colour = _closed_palette[_closed_idx % len(_closed_palette)]; _closed_idx += 1
        # Distinct colour per line (open vs closed palettes), not one
        # shared colour that blends with the bow-shock/magnetopause surfaces.
        objects.append(_line("Open field lines" if is_open else "Closed field lines",
                             line, colour, 2, m.get("dash", "solid"), "field_line", show))
    if len(orb) >= 2:
        # Unconditional visible polyline through *all* orbit points
        # (past/future/segment splits below are overlays, not the track).
        objects.append(_line("orbit_line", [p["gsm_re"] for p in orb], "#ff2fd6", 3, "solid", "orbit", False))
    kind = scene.get("orbit_kind", "")
    if kind in ("l1_transfer", "libration_transfer"):
        objects.append(_line("transfer_phase", [p["gsm_re"] for p in orb], "#ff8c1a", 3, "dash", "orbit", True))
    elif kind in ("halo", "l1_halo", "l2_halo", "eml1_halo"):
        objects.append(_line("halo_phase", [p["gsm_re"] for p in orb], "#e056e8", 3, "solid", "orbit", True))
    past = [p for p in orb if p["time"] <= ts]; future = [p for p in orb if p["time"] > ts]
    if past: objects.append(_line("orbit", [p["gsm_re"] for p in past], "rgba(120,120,120,0.6)", 2, "solid", "orbit", True))
    if future: objects.append(_line("orbit_future", [p["gsm_re"] for p in future], "gray", 2, "dash", "orbit"))
    run = []
    for p in orb:
        if run and run[-1]["regime"] != p["regime"]: 
            if len(run) >= 2: objects.append(_line(f"orbit_segment_{run[0]['regime']}", [q["gsm_re"] for q in run], REGIME_COLORS.get(run[0]["regime"], "yellow"), 3, "solid", "orbit"))
            run = []
        run.append(p)
    if len(run) >= 2: objects.append(_line(f"orbit_segment_{run[0]['regime']}", [q["gsm_re"] for q in run], REGIME_COLORS.get(run[0]["regime"], "yellow"), 3, "solid", "orbit"))
    now_idx = 0
    if orb:
        objects.append(_points("orbit_points", [p["gsm_re"] for p in orb], "rgba(255,255,255,0.9)", _orbit_point_size(x_range, yz_range), "orbit",
                               [_orbit_customdata(p, i) for i, p in enumerate(orb)]))
        for i, p in enumerate(orb):
            if p["time"] <= ts: now_idx = i
        np_ = orb[now_idx]
        objects.append({"name": "NOW", "type": "marker", "layer": "orbit", "color": "yellow", "size": _orbit_point_size(x_range, yz_range),
                       "point": [float(v) for v in np_["gsm_re"]],
                       "text": f"{np_['time']} MLT {np_.get('mlt', np_.get('mlt_h'))} {np_['regime']}", "index": now_idx})
        v = np_.get("velocity_gsm_kms", [0, 0, 0]) or [0, 0, 0]
        objects.append(_line("velocity", [[np_["gsm_re"][0], np_["gsm_re"][1], np_["gsm_re"][2]],
                             [np_["gsm_re"][0] + v[0] * 0.05, np_["gsm_re"][1] + v[1] * 0.05, np_["gsm_re"][2] + v[2] * 0.05]],
                             "#ff5a5a", 3, "solid", "orbit"))
    bs = scene.get("slice_xz", {}).get("bow_shock", {})
    if bs.get("x"): objects.append(_line("bow_shock_contour", [[x, 0, z] for x, z in zip(bs["x"], bs["z"])], "#2fd67e", 2, "solid", "bow_shock"))
    # Magnetopause contour from the X-Z slice (y=0 plane), distinct from the surface.
    mp = scene.get("slice_xz", {}).get("magnetopause", {})
    if mp.get("x"): objects.append(_line("magnetopause_contour", [[x, 0, z] for x, z in zip(mp["x"], mp["z"])], "#ff8c1a", 2, "solid", "magnetopause"))
    objects.append(_line("sun_arrow", [[16, 0, 0], [25, 0, 0]], "#ffd166", 1, "solid", "sun_arrow"))
    if scene.get("moon_marker_gsm"):
        mm = scene["moon_marker_gsm"]; ring_r = math.hypot(mm[0], mm[1]) or 60.3
        ring = [(math.cos(a) * ring_r, math.sin(a) * ring_r, 0.0) for a in [2 * math.pi * i / 72 for i in range(73)]]
        objects.append(_line("moon_ring", ring, "#cdd6e4", 1, "solid", "reference_orbits"))
        objects.append({"name": "moon_marker", "type": "marker", "layer": "reference_orbits", "color": "#e8eef5", "size": 5,
                       "point": [float(v) for v in mm], "text": "Moon ~60.3 R_E"})
    if scene.get("libration_point_gsm"):
        mm = scene["libration_point_gsm"]
        objects.append({"name": "libration_point_gsm", "type": "marker", "layer": "reference_orbits", "color": "#ffd166", "size": 7,
                       "point": [float(v) for v in mm], "text": f"L1/L2 {mm[0]:.1f} R_E"})
        if kind in ("halo", "l1_halo", "l2_halo", "eml1_halo") and orb:
            objects.append(_line("halo_loop", [p["gsm_re"] for p in orb], "#e056e8", 2, "solid", "orbit"))
    for ref in scene.get("reference_orbits", []):
        if ref.get("points"): objects.append(_line(f"reference_{ref.get('id', 'orbit')}", ref["points"], "grey", 1, "dash", "reference_orbits"))
    if scene.get("show_all_orbits"):
        for ref in scene.get("reference_orbits", []):
            if ref.get("points"): objects.append(_line(f"show_all_{ref.get('id', 'orbit')}", ref["points"], "white", 1, "dash", "reference_orbits"))
    # data/layout contract: trace-like rows derived from objects.
    data = []
    for o in objects:
        if o["type"] == "surface":
            data.append({"name": o["name"], "type": "surface", "x": o["x"], "y": o["y"], "z": o["z"],
                         "color": o["color"], "opacity": o["opacity"], "showlegend": o["showlegend"]})
        elif o["type"] == "line":
            data.append({"name": o["name"], "type": "line", "x": [p[0] for p in o["points"]],
                        "y": [p[1] for p in o["points"]], "z": [p[2] for p in o["points"]],
                        "line": {"color": o["color"], "width": o["width"], "dash": o["dash"]}, "showlegend": o["showlegend"]})
        elif o["type"] == "points":
            data.append({"name": o["name"], "type": "points", "x": [p[0] for p in o["points"]],
                         "y": [p[1] for p in o["points"]], "z": [p[2] for p in o["points"]],
                         "marker": {"size": o["size"], "color": o["color"]}, "customdata": o["customdata"], "showlegend": False})
        else:
            data.append({"name": o["name"], "type": "marker", "x": [o["point"][0]], "y": [o["point"][1]],
                         "z": [o["point"][2]], "marker": {"size": o["size"], "color": o["color"]},
                         "text": [o.get("text", "")], "showlegend": False})
    layout = {"title": f"Telemetry Cockpit — P_dyn={scene.get('p_dyn_npa')} nPa, R_mp={scene.get('r_mp_re')} R_E",
        "showlegend": True, "legend": {"title": "Orange=magnetopause · green/dashed=shock/open lines",
        "x": 0.5, "y": 0.02, "orientation": "h", "xanchor": "center", "yanchor": "bottom", "font": {"size": 10}},
        "paper_bgcolor": "#05070d", "plot_bgcolor": "#05070d", "margin": {"l": 0, "r": 0, "t": 60, "b": 40},
        "scene": {"xaxis_title": "+X Sun", "yaxis_title": "+Y Dusk", "zaxis_title": "+Z North",
            "aspectmode": "data", "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 1.0}},
            "xaxis": {"title": "+X Sun", "range": list(x_range), "showbackground": False, "gridcolor": "#223"},
            "yaxis": {"title": "+Y Dusk", "range": list(yz_range), "showbackground": False, "gridcolor": "#223"},
            "zaxis": {"title": "+Z North", "range": list(yz_range), "showbackground": False, "gridcolor": "#223"}}}
    contours = {}
    for key in ("slice_xz", "slice_xy", "slice_yz"):
        if key in scene: contours[key] = scene[key]
    _cam_scale = max(abs(x_range[1] - x_range[0]), abs(yz_range[1] - yz_range[0]), 10.0) / 2.0
    return {"type": "threejs", "version": 1, "title": layout["title"], "data": data, "layout": layout,
            "objects": objects, "contours": contours, "orbit_points": orb,
            "now_index": now_idx, "now": (next((o for o in objects if o["name"] == "NOW"), None) if orb else None),
            "velocity": next((o for o in objects if o["name"] == "velocity"), None),
            "x_range": list(x_range), "yz_range": list(yz_range),
            "camera": {"position": [1.5 * _cam_scale, 1.5 * _cam_scale, 1.0 * _cam_scale], "eye": {"x": 1.5, "y": 1.5, "z": 1.0}}}

THREEJS_SCRIPT = r"""
(function(){
  var payload = window.__threejsPayload || JSON.parse(document.getElementById('threejs-data').textContent);
  window.__threejsPayload = payload;
  var wrap = document.getElementById('threejs-wrap');
  if(!wrap || !window.THREE) return;
  // Single-renderer guard: dispose any previous renderer (refetch/re-run)
  // and remove its canvas so exactly one <canvas id="threejs-canvas">
  // ever exists in #threejs-wrap. Without this a second WebGLRenderer
  // is appended alongside the old one: mobile shows scene twice.
  if(window.__threejsOrbitControls && window.__threejsOrbitControls.dispose){ try{ window.__threejsOrbitControls.dispose(); }catch(e){} }
  if(window.__threejsRenderer){ try{ window.__threejsRenderer.dispose(); }catch(e){} try{ var _oldEl=window.__threejsRenderer.domElement; if(_oldEl && _oldEl.parentNode) _oldEl.parentNode.removeChild(_oldEl); }catch(e){} window.__threejsRenderer=null; window.__threejsOrbitControls=null; window.__threejsScene=null; window.__threejsCamera=null; window.__threejsGroups=null; window.__threejsGeneration=(window.__threejsGeneration||0)+1; }
  wrap.querySelectorAll('canvas').forEach(function(c){ c.remove(); });
  var THREE = window.THREE;
  var renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(window.devicePixelRatio||1);
  renderer.setSize(wrap.clientWidth||600, wrap.clientHeight||400);
  renderer.setClearColor(0x05070d);
  wrap.appendChild(renderer.domElement);
  renderer.domElement.id = 'threejs-canvas';
  var scene = new THREE.Scene();
  // Lights: MeshPhongMaterial surfaces are black without lights.
  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  var _sun = new THREE.DirectionalLight(0xffffff, 1.2); _sun.position.set(50, 50, 35); scene.add(_sun);
  var camera = new THREE.PerspectiveCamera(50, (wrap.clientWidth||600)/(wrap.clientHeight||400), 0.1, 2000);
  var eye = (payload.layout && payload.layout.scene && payload.layout.scene.camera && payload.layout.scene.camera.eye) || {x:1.5,y:1.5,z:1.0};
  var scale = Math.max(Math.abs(payload.x_range[1]-payload.x_range[0]), Math.abs(payload.yz_range[1]-payload.yz_range[0]), 10) / 2;
  camera.position.set(eye.x*scale, eye.y*scale, eye.z*scale);
  camera.lookAt(0, 0, 0);
  var groups = {}; var pickables = []; var nowMarker=null, velLine=null, velLineObj=null;
  function groupFor(layer){ if(!groups[layer]){ groups[layer]=new THREE.Group(); groups[layer].name=layer; scene.add(groups[layer]); } return groups[layer]; }
  function colorOf(c){ try{ return new THREE.Color(c); }catch(e){ return new THREE.Color(0xffffff); } }
  function surface(obj){
    var nx=obj.cols, ny=obj.rows, geo=new THREE.BufferGeometry();
    var pos=[], idx=0;
    for(var j=0;j<ny;j++) for(var i=0;i<nx;i++) pos.push(obj.x[j][i], obj.y[j][i], obj.z[j][i]);
    var indices=[];
    for(var j=0;j<ny-1;j++) for(var i=0;i<nx-1;i++){ var a=j*nx+i, b=a+1, c=a+nx, d=c+1; indices.push(a,b,c, b,d,c); }
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos,3)); geo.setIndex(indices); geo.computeVertexNormals();
    var mesh=new THREE.Mesh(geo, new THREE.MeshPhongMaterial({color:colorOf(obj.color), transparent:true, opacity:obj.opacity, side:THREE.DoubleSide}));
    return mesh;
  }
  payload.objects.forEach(function(obj){
    var g=groupFor(obj.layer||obj.name);
    if(obj.type==='surface'){ g.add(surface(obj)); }
    else if(obj.type==='fill'){ var mesh=new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({color:colorOf(obj.color), transparent:true, opacity:obj.opacity, side:THREE.DoubleSide})); g.add(mesh); }
    else if(obj.type==='line'){
      var pts=obj.points.map(function(p){ return new THREE.Vector3(p[0],p[1],p[2]); });
      var geo=new THREE.BufferGeometry().setFromPoints(pts);
      var mat=new THREE.LineDashedMaterial({color:colorOf(obj.color), linewidth:obj.width||1, dashSize:1, gapSize:1});
      var line=new THREE.Line(geo, obj.dash==='dash'?mat:new THREE.LineBasicMaterial({color:colorOf(obj.color)}));
      if(obj.dash==='dash') line.computeLineDistances();
      line.userData={name:obj.name}; g.add(line); if(obj.name==='velocity'){ velLineObj=line; }
    } else if(obj.type==='points'){
      // Small white sphere markers only (no big THREE.Points dots): one
      // sphere per point, radius scaled by the scene range via obj.size
      // (100/span, capped 0.3..2.0; radius = size/10 RE).
      var radius=Math.max(0.03, (obj.size||1)/10);
      obj.points.forEach(function(pt, pi){
        var mesh=new THREE.Mesh(new THREE.SphereGeometry(radius,12,8), new THREE.MeshBasicMaterial({color:0xffffff}));
        mesh.position.set(pt[0], pt[1], pt[2]);
        mesh.userData={name:obj.name, customdata:(obj.customdata&&obj.customdata[pi])||null, index:pi};
        g.add(mesh); pickables.push(mesh);
      });
    } else if(obj.type==='marker'){
      var mesh=new THREE.Mesh(new THREE.SphereGeometry(obj.size/10||0.5,16,12), new THREE.MeshBasicMaterial({color:colorOf(obj.color)}));
      mesh.position.set(obj.point[0], obj.point[1], obj.point[2]);
      mesh.userData={name:obj.name, text:obj.text};
      g.add(mesh); pickables.push(mesh);
      if(obj.name==='NOW'){ nowMarker=mesh; }
      if(obj.name==='velocity'){ velLine=mesh; }
    }
  });
  // Velocity as a line from NOW (rebuilt in threejsUpdateNow).
  window.__threejsGroups = groups; window.__threejsScene = scene; window.__threejsCamera = camera; window.__threejsRenderer = renderer;
  window.threejsUpdateNow = function(idx){
    var orb=payload.orbit_points||[]; if(!orb.length||!Number.isInteger(idx)) return;
    var p=orb[Math.max(0, Math.min(orb.length-1, idx))];
    if(nowMarker){ nowMarker.position.set(p.gsm_re[0], p.gsm_re[1], p.gsm_re[2]);
      nowMarker.userData.text = p.time + ' MLT ' + (p.mlt!==undefined?p.mlt:(p.mlt_h!==undefined?p.mlt_h:'')) + ' ' + (p.regime||''); }
    // velocity vector: remove the static initial line and any previous rebuild,
    // then draw the vector for the scrubbed point only.
    var vg=groupFor('orbit');
    if(velLineObj){ vg.remove(velLineObj); velLineObj=null; }
    var old=vg.getObjectByName('threejs-velocity-line'); if(old) vg.remove(old);
    if(p.velocity_gsm_kms){
      var v=p.velocity_gsm_kms, s=0.05;
      var line=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(p.gsm_re[0],p.gsm_re[1],p.gsm_re[2]),
        new THREE.Vector3(p.gsm_re[0]+v[0]*s, p.gsm_re[1]+v[1]*s, p.gsm_re[2]+v[2]*s)]),
        new THREE.LineBasicMaterial({color:0xff5a5a}));
      line.name='threejs-velocity-line'; vg.add(line);
    }
  };
  window.threejsSetLayer = function(layer, visible){ var key=layer; if(key==='dipole_axis') key='dipole'; if(key==='field_lines') key='field_line'; if(key==='field_line') key='field_line'; var g=groups[key]; if(g) g.visible=!!visible; if(window.threejsSetSliceLayer) window.threejsSetSliceLayer(layer, visible); };
  window.setThreejsRange = function(x_range, yz_range){
    payload.x_range=x_range; payload.yz_range=yz_range;
    if(payload.layout && payload.layout.scene){
      payload.layout.scene.xaxis.range=x_range;
      payload.layout.scene.yaxis.range=yz_range;
      payload.layout.scene.zaxis.range=yz_range;
    }
    var s=Math.max(Math.abs(x_range[1]-x_range[0]), Math.abs(yz_range[1]-yz_range[0]), 10)/2;
    var eye=(payload.layout && payload.layout.scene && payload.layout.scene.camera && payload.layout.scene.camera.eye) || {x:1.5,y:1.5,z:1.0};
    camera.position.set(eye.x*s, eye.y*s, eye.z*s);
    camera.lookAt(0,0,0);
  };
  window.__applyThreejsLayers = function(){ if(window.__layerState){ Object.keys(window.__layerState).forEach(function(k){ if(window.threejsSetLayer) window.threejsSetLayer(k, window.__layerState[k]); }); } };
  var ray=new THREE.Raycaster(); var mouse=new THREE.Vector2();
  renderer.domElement.addEventListener('click', function(e){
    if(window.__sliceLastDragMoved && window.__sliceLastDragMoved>5) return;
    var r=renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX-r.left)/r.width)*2-1, -((e.clientY-r.top)/r.height)*2+1);
    ray.setFromCamera(mouse, camera);
    var hits=ray.intersectObjects(pickables);
    if(hits.length && hits[0].object.userData.customdata && hits[0].object.userData.customdata.length){
      var cd=hits[0].object.userData.customdata; var idx=Number(cd && cd[0]); if(Number.isInteger(idx) && window.update) window.update(idx);
    }
  });
  window.__threejsOrbitControlsUpdate = function(){ if(window.__threejsOrbitControls) window.__threejsOrbitControls.update(); };
  window.__threejsGeneration = window.__threejsGeneration || 0;
  var _generation = window.__threejsGeneration;
  function animate(){ if(window.__threejsGeneration !== _generation) return; requestAnimationFrame(animate); if(window.__threejsOrbitControls) window.__threejsOrbitControls.update(); renderer.render(scene, camera); }
  window.__threejsAnimate = animate;
  animate();
  if(payload.now_index!==undefined) window.threejsUpdateNow(payload.now_index);
})();
"""

THREEJS_ORBIT_SCRIPT = '\n<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>\n<script type="module">\nimport { OrbitControls } from \'three/addons/controls/OrbitControls.js\';\n(function(){\n  var renderer = window.__threejsRenderer, camera = window.__threejsCamera, scene = window.__threejsScene;\n  var wrap = document.getElementById(\'threejs-wrap\');\n  if(!renderer || !camera || !wrap) return;\n  if(window.__threejsOrbitControls && window.__threejsOrbitControls.dispose){ try{ window.__threejsOrbitControls.dispose(); }catch(e){} window.__threejsOrbitControls=null; }\n  var controls = new OrbitControls(camera, renderer.domElement);\n  controls.enableDamping = true; controls.dampingFactor = 0.08;\n  controls.enablePan = true; controls.enableZoom = true; controls.enableRotate = true;\n  controls.update();\n  window.__threejsOrbitControls = controls; window.__threejsControls = controls;\n  window.resetThreejsView = function(){ var payload=window.__threejsPayload||{}; var eye=(payload.layout&&payload.layout.scene&&payload.layout.scene.camera&&payload.layout.scene.camera.eye)||{x:1.5,y:1.5,z:1.0}; var scale=Math.max(Math.abs((payload.x_range||[-25,25])[1]-(payload.x_range||[-25,25])[0]), Math.abs((payload.yz_range||[-25,25])[1]-(payload.yz_range||[-25,25])[0]), 10)/2; camera.position.set(eye.x*scale, eye.y*scale, eye.z*scale); controls.target.set(0,0,0); controls.update(); };\n  window.threejsResetView = window.resetThreejsView; window.resetView = window.resetThreejsView;\n  var btn = document.getElementById(\'reset-view\');\n  if(btn && !btn.dataset.bound){ btn.dataset.bound=\'1\'; btn.addEventListener(\'click\', window.resetThreejsView); }\n  // Keep the existing render loop in sync: OrbitControls updates in animate via update() if present.\n  if(window.__threejsAnimate){ /* handled by animate loop calling controls.update */ }\n})();\n</script>'

THREEJS_IMPORTMAP = '<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>'
THREEJS_ORBIT_MODULE = THREEJS_ORBIT_SCRIPT.split('\n', 1)[1]

def build_threejs_html(scene):
    payload = build_threejs_scene(scene)
    data_json = json.dumps(payload)
    return ('<div id="threejs-wrap" style="width:100%;height:100%;min-height:300px;position:relative">'
            '<button id="reset-view" type="button" title="Reset view" style="position:absolute;top:8px;right:8px;z-index:10;z-index:10">Reset view</button>'
            + THREEJS_IMPORTMAP + '\n'
            f'<script type="application/json" id="threejs-data">{data_json}</script>'
            f'<script>{LOCAL_THREE_JS}</script>'
            f'<script>{THREEJS_SCRIPT}</script>'
            + THREEJS_ORBIT_MODULE + '</div>')

# --- 2D plane (slice) Three.js builder ---
__all__ += ["build_threejs_slice", "build_threejs_slice_html"]

PLANE_AXES = {
    "xz": {"horiz": "x", "vert": "z", "fixed": 1, "horiz_label": "+X Sun", "vert_label": "+Z North"},
    "xy": {"horiz": "x", "vert": "y", "fixed": 2, "horiz_label": "+X Sun", "vert_label": "+Y Dusk"},
    "yz": {"horiz": "y", "vert": "z", "fixed": 0, "horiz_label": "+Y Dusk", "vert_label": "+Z North"},
}

def _slice_xy_pairs(d, horiz, vert):
    if not isinstance(d, dict): return []
    return [[float(v) for v in (d.get(horiz, []), d.get(vert, []))] for _ in [0]] if False else [[float(h), float(v)] for h, v in zip(d.get(horiz, []), d.get(vert, []))]

def _slice_fill(name, pts2, color, opacity, layer=None):
    return {"name": name, "type": "fill", "layer": layer or name, "color": color, "opacity": opacity, "points": pts2, "showlegend": False}

def build_threejs_slice(plane="xz", data=None, orbit=None, libration_point_gsm=None, p_dyn=None, bz_nt=None, reference_orbits=None):
    if plane not in PLANE_AXES:
        raise ValueError(f"plane must be one of {tuple(PLANE_AXES)}, got {plane!r}")
    ax = PLANE_AXES[plane]; h, v = ax["horiz"], ax["vert"]
    # data may be full build_cross_section() dict or a scene slice dict
    # (keys magnetopause/bow_shock/earth with horiz/vert arrays).
    d = data or {}
    def contour(name):
        return _slice_xy_pairs(d.get(name, {}), h, v)
    mp, bs, earth = contour("magnetopause"), contour("bow_shock"), contour("earth")
    objects = []
    if bs: objects.append(_slice_fill("bow_shock_fill", bs, "#4fc3f7", 0.18, "bow_shock"))
    if mp: objects.append(_slice_fill("magnetosphere_fill", mp, "#2fd67e", 0.18, "magnetopause"))
    if earth: objects.append(_slice_fill("earth_fill", earth, "#1e64b4", 0.55, "earth"))
    if mp: objects.append(_line("magnetopause", mp, "#ff8c1a", 2, "solid", "magnetopause", True))
    if bs: objects.append(_line("bow_shock", bs, "#2fd67e", 2, "dash", "bow_shock", True))
    if earth: objects.append(_line("earth", earth, "#8fd7ff", 1, "solid", "earth"))
    # Radiation belts: full data or synthesized from radii.
    belts = d.get("radiation_belts") or [{"radius_re": r} for r in (1.5, 2.5, 3.5, 4.5)]
    for b in belts:
        pts = _slice_xy_pairs(b, h, v) if b.get(h) and b.get(v) else [[float(r * math.cos(2*math.pi*i/72)), float(r * math.sin(2*math.pi*i/72))] for i, r in enumerate([b["radius_re"]]*72)] if False else None
        if not pts:
            r = float(b["radius_re"]); pts = [[r*math.cos(2*math.pi*i/72), r*math.sin(2*math.pi*i/72)] for i in range(73)]
        objects.append(_line(f"radiation_belt_{b['radius_re']}", pts, "#ffd166", 1, "dash", "radiation_belts"))
    # Plasma sheet / neutral sheet (full data only; synthesize default for scene slices)
    ps = d.get("plasma_sheet")
    if ps and "polygon_x" in ps and h == "x":
        axis = ps.get("axis", v)
        # polygon_x is in x-coord; for yz horiz is y, so map accordingly
        if h == "x":
            poly = [[float(x), float(y)] for x, y in zip(ps["polygon_x"], ps.get("polygon_"+axis, [0.0]*len(ps["polygon_x"])))]
        else:
            # yz: polygon_x values are the horiz (y) values, axis is vert
            poly = [[float(x), float(y)] for x, y in zip(ps["polygon_x"], ps.get("polygon_"+axis, [0.0]*len(ps["polygon_x"])))]
        objects.append(_slice_fill("plasma_sheet", poly, "#ff5a5a", 0.55, "plasma_sheet"))
    elif h == "x":
        objects.append(_slice_fill("plasma_sheet", [[-8.0, 1.0], [-20.0, 1.0], [-20.0, -1.0], [-8.0, -1.0]], "#ff5a5a", 0.55, "plasma_sheet"))
    ns = d.get("neutral_sheet")
    if ns and ns.get("x") and ns.get(v):
        objects.append(_line("neutral_sheet", [[float(x), float(y)] for x, y in zip(ns["x"], ns[v])], "#ff5a5a", 1, "solid", "plasma_sheet"))
    for fl in d.get("field_lines", []):
        pts = _slice_xy_pairs(fl, h, v)
        if len(pts) >= 2: objects.append(_line("field_line", pts, "cyan", 1, "solid", "field_line"))
    for c in d.get("cusps", []):
        if h in c and v in c:
            objects.append({"name": c.get("label", "cusp"), "type": "marker", "layer": "cusps", "color": "#ffffff", "size": 5, "point": [float(c[h]), float(c[v])], "text": c.get("label", "cusp")})
    for a in d.get("solar_wind_arrows", []):
        s, e = a.get("start", {}), a.get("end", {})
        if h in s and h in e and v in s and v in e:
            objects.append(_line("solar_wind_arrow", [[float(s[h]), float(s[v])], [float(e[h]), float(e[v])]], "#4fc3f7", 1, "solid", "solar_wind"))
    lib = libration_point_gsm or d.get("libration_point_gsm")
    if lib:
        idx = {"x": 0, "y": 1, "z": 2}[h]; idxv = {"x": 0, "y": 1, "z": 2}[v]
        objects.append({"name": "libration_point_gsm", "type": "marker", "layer": "reference_orbits", "color": "#ffd166", "size": 7, "point": [float(lib[idx]), float(lib[idxv])], "text": f"L1/L2 {lib[0]:.1f} R_E"})

    # Dipole axis: Z axis. In xz/yz it is the vertical axis; in xy it
    # projects to a point at the origin.
    if v == "z":
        objects.append(_line("dipole_axis", [[0.0, -1.5], [0.0, 1.5]], "#ffffff", 2, "dash", "dipole"))
    else:
        objects.append({"name": "dipole_axis", "type": "marker", "layer": "dipole", "color": "#ffffff", "size": 5, "point": [0.0, 0.0], "text": "Dipole axis (Z, out of plane)"})
    # Reference orbits projected onto this plane (dashed rings / tracks).
    _ref = reference_orbits or (data or {}).get("reference_orbits") or []
    _hi, _vi = {"x": 0, "y": 1, "z": 2}[h], {"x": 0, "y": 1, "z": 2}[v]
    for _r in _ref:
        _pts = _r.get("points") or []
        if len(_pts) >= 2 and all(len(pt) > max(_hi, _vi) for pt in _pts):
            objects.append(_line(f"reference_{_r.get('id', 'orbit')}", [[float(pt[_hi]), float(pt[_vi])] for pt in _pts], "grey", 1, "dash", "reference_orbits"))
    # Characteristic plane points: expected n, V, Bz and regime from the
    # local model (drivers/local_environment).  Rendered as markers +
    # text labels so the slice shows the values, not just boundaries.
    _cp = d.get("characteristic_points")
    if not _cp:
        try:
            from solarwind.infrastructure.viz.cross_section import characteristic_points as _cp_fn
            _cp = _cp_fn(plane, drivers=d.get("drivers"), p_dyn=p_dyn, bz_nt=bz_nt)
        except Exception:
            _cp = []
    for _pt in _cp or []:
        _fmt = lambda v: "—" if v is None else f"{v:g}"
        _txt = f"{_pt.get('name')}: n={_fmt(_pt.get('n_cm3'))} V={_fmt(_pt.get('v_kms'))} Bz={_fmt(_pt.get('bz_nt'))} {_pt.get('regime', '')}"
        objects.append({"name": f"characteristic_{_pt.get('name', 'point')}", "type": "marker",
                      "layer": "characteristic_points", "color": "#ffd166", "size": 4,
                      "point": [float(_pt["point"][0]), float(_pt["point"][1])], "text": _txt,
                      "characteristic": _pt})
    characteristic_points = _cp or []
    # Orbit projection onto this plane
    orb = orbit or []
    if orb:
        proj = [[float(p["gsm_re"][{"x":0,"y":1,"z":2}[h]]), float(p["gsm_re"][{"x":0,"y":1,"z":2}[v]])] for p in orb if p.get("gsm_re")]
        if proj: objects.append(_line("orbit_projection", proj if len(proj) >= 2 else [proj[0], proj[0]], "#ffffff", 1, "solid", "orbit", True))
        # Size inversely proportional to the (preliminary) plane span, capped,
        # computed from contours already in `objects` so it reflects the
        # actual rendered range rather than a fixed huge value.
        _pre_h, _pre_v = [], []
        for _pt in proj:
            _pre_h.append(_pt[0]); _pre_v.append(_pt[1])
        for _o in objects:
            if _o["type"] in ("line", "fill", "marker"):
                for _pt in (_o.get("points") or [ _o.get("point") ]):
                    _pre_h.append(_pt[0]); _pre_v.append(_pt[1])
        _span_h = (max(_pre_h) - min(_pre_h)) if _pre_h else 50.0
        _span_v = (max(_pre_v) - min(_pre_v)) if _pre_v else 50.0
        objects.append(_points("orbit_points_2d", proj, "rgba(255,255,255,0.85)", _orbit_point_size((0.0, _span_h), (0.0, _span_v)), "orbit", [_orbit_customdata(p, i) for i, p in enumerate(orb)]))
        now_idx = 0
        for i, p in enumerate(orb):
            if p.get("time", "") <= (d.get("timestamp_utc", "") or "") and i < len(proj): now_idx = i
        if proj:
            objects.append({"name": "NOW_2d", "type": "marker", "layer": "orbit", "color": "yellow", "size": _orbit_point_size((0.0, _span_h), (0.0, _span_v)), "point": proj[now_idx], "text": orb[now_idx].get("time", ""), "index": now_idx})
            vv = orb[now_idx].get("velocity_gsm_kms") or [0, 0, 0]
            objects.append(_line("velocity_2d", [proj[now_idx], [proj[now_idx][0] + float(vv[{"x":0,"y":1,"z":2}[h]])*0.05, proj[now_idx][1] + float(vv[{"x":0,"y":1,"z":2}[v]])*0.05]], "#ff5a5a", 2, "solid", "orbit"))
    # Range from contours + orbit, padded
    vals_h, vals_v = [], []
    for o in objects:
        if o["type"] in ("line", "fill", "marker"):
            pts = o.get("points") or [o.get("point")]
            for p in pts: vals_h.append(p[0]); vals_v.append(p[1])
    def _range(vals, fallback=(-25.0, 25.0)):
        if not vals: return fallback
        lo, hi = min(vals), max(vals); pad = max(2.0, (hi-lo)*0.15)
        return [lo-pad, hi+pad]
    horiz_range, vert_range = _range(vals_h), _range(vals_v)
    labels = [{"text": ax["horiz_label"], "position": [horiz_range[1], vert_range[1]], "anchor": "end"},
              {"text": ax["vert_label"], "position": [horiz_range[0], vert_range[1]], "anchor": "start"}]
    data_rows = []
    for o in objects:
        if o["type"] == "fill":
            data_rows.append({"name": o["name"], "type": "fill", "x": [p[0] for p in o["points"]], "y": [p[1] for p in o["points"]], "color": o["color"], "opacity": o["opacity"]})
        elif o["type"] == "line":
            data_rows.append({"name": o["name"], "type": "line", "x": [p[0] for p in o["points"]], "y": [p[1] for p in o["points"]], "line": {"color": o["color"], "width": o["width"], "dash": o["dash"]}, "showlegend": o.get("showlegend", False)})
        elif o["type"] == "points":
            data_rows.append({"name": o["name"], "type": "points", "x": [p[0] for p in o["points"]], "y": [p[1] for p in o["points"]], "marker": {"size": o["size"], "color": o["color"]}, "customdata": o.get("customdata", []), "showlegend": False})
        else:
            data_rows.append({"name": o["name"], "type": "marker", "x": [o["point"][0]], "y": [o["point"][1]], "marker": {"size": o["size"], "color": o["color"]}, "text": [o.get("text", "")], "showlegend": False})
    layout = {"title": f"Cross-section {plane.upper()} — R_mp={d.get('r_mp_re')} R_E", "paper_bgcolor": "#05070d", "plot_bgcolor": "#05070d",
              "xaxis": {"title": ax["horiz_label"], "range": horiz_range}, "yaxis": {"title": ax["vert_label"], "range": vert_range},
              "aspectmode": "data"}
    return {"type": "threejs_slice", "version": 1, "plane": plane, "horiz": h, "vert": v,
            "horiz_label": ax["horiz_label"], "vert_label": ax["vert_label"], "labels": labels,
            "data": data_rows, "layout": layout, "objects": objects,
            "orbit_points": orb, "orbit_projection_points": ([[float(p["gsm_re"][{"x":0,"y":1,"z":2}[h]]), float(p["gsm_re"][{"x":0,"y":1,"z":2}[v]])] for p in orb if p.get("gsm_re")] if orb else []), "now_index": now_idx if orb else 0,
            "horiz_range": horiz_range, "vert_range": vert_range, "x_range": horiz_range, "yz_range": vert_range,
            "characteristic_points": characteristic_points,
            "p_dyn_npa": d.get("p_dyn_npa", p_dyn), "bz_gsm_nt": d.get("bz_gsm_nt", bz_nt), "r_mp_re": d.get("r_mp_re")}

THREEJS_SLICE_SCRIPT = r"""
(function(){
  window.__threejsSliceScript = document.currentScript ? document.currentScript.textContent : '';
  var wrap = document.getElementById('slice3d-wrap');
  if(!wrap || !window.THREE) return;
  var payload = JSON.parse(document.getElementById('slice3d-data').textContent);
  window.__threejsSlicePayload = payload;
  // Single-renderer guard: dispose previous slice renderer and remove
  // its canvas before creating a new one (prevents duplicate slice canvas
  // when rebuildSlice re-runs this script).
  if(window.__threejsSliceRenderer){ try{ window.__threejsSliceRenderer.dispose(); }catch(e){} try{ var _oldSliceEl=window.__threejsSliceRenderer.domElement; if(_oldSliceEl && _oldSliceEl.parentNode) _oldSliceEl.parentNode.removeChild(_oldSliceEl); }catch(e){} window.__threejsSliceRenderer=null; window.__threejsSliceScene=null; window.__threejsSliceCamera=null; window.__threejsSliceGroups=null; window.__threejsSliceGeneration=(window.__threejsSliceGeneration||0)+1; }
  wrap.querySelectorAll('canvas').forEach(function(c){ c.remove(); });
  var THREE = window.THREE;
  var renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(window.devicePixelRatio||1);
  renderer.setSize(wrap.clientWidth||900, wrap.clientHeight||360);
  renderer.setClearColor(0x05070d);
  wrap.appendChild(renderer.domElement); renderer.domElement.id='slice3d-canvas';
  var scene = new THREE.Scene();
  var w = wrap.clientWidth||900, hgt = wrap.clientHeight||360;
  var hr = payload.horiz_range, vr = payload.vert_range;
  // Equal scale on both axes: horiz/vert spans must have ratio = canvas
  // width/height, otherwise pixels-per-RE differ per axis (distortion).
  // Expand only the smaller dimension (preserving centre/content) so
  // x_range and yz_range share one scale.
  function _equalScaleView(left, right, top, bottom){
    var w = wrap.clientWidth||900, h = wrap.clientHeight||360;
    var aspect = w/h;
    var hspan = right-left, vspan = top-bottom;
    var vspan2 = Math.max(vspan, hspan/aspect);
    var hspan2 = vspan2*aspect;
    var cx=(left+right)/2, cy=(top+bottom)/2;
    return { left: cx-hspan2/2, right: cx+hspan2/2, top: cy+vspan2/2, bottom: cy-vspan2/2 };
  }
  var _initialView = _equalScaleView(hr[0], hr[1], vr[1], vr[0]);
  var cam = new THREE.OrthographicCamera(_initialView.left, _initialView.right, _initialView.top, _initialView.bottom, 0.1, 10);
  cam.position.set(0, 0, 5); cam.lookAt(0, 0, 0);
  var _sliceView = { left: _initialView.left, right: _initialView.right, top: _initialView.top, bottom: _initialView.bottom };
  var _sliceInitial = { left: _initialView.left, right: _initialView.right, top: _initialView.top, bottom: _initialView.bottom };
  window.__threejsSliceView = _sliceView; window.__threejsSliceCamera = cam; window.__threejsSliceControls = _sliceView;
  function _applySliceView(){ cam.left=_sliceView.left; cam.right=_sliceView.right; cam.top=_sliceView.top; cam.bottom=_sliceView.bottom; cam.updateProjectionMatrix(); }
  function _sliceResetView(){ _sliceView.left=_sliceInitial.left; _sliceView.right=_sliceInitial.right; _sliceView.top=_sliceInitial.top; _sliceView.bottom=_sliceInitial.bottom; _applySliceView(); }
  window.resetSliceView = _sliceResetView; window.threejsResetSliceView = _sliceResetView; window.resetSlice = _sliceResetView; window.reset2dView = _sliceResetView;
  window.sliceResetView = _sliceResetView;
  // Wheel zoom: scale view around cursor (data coords), clamped.
  renderer.domElement.addEventListener('wheel', function(e){ e.preventDefault();
    var r=renderer.domElement.getBoundingClientRect();
    var fx=(e.clientX-r.left)/r.width, fy=1-(e.clientY-r.top)/r.height;
    var cx=_sliceView.left+fx*(_sliceView.right-_sliceView.left), cy=_sliceView.bottom+fy*(_sliceView.top-_sliceView.bottom);
    var factor = e.deltaY>0 ? 1.12 : 0.89;
    var w=(_sliceView.right-_sliceView.left)*factor, h=(_sliceView.top-_sliceView.bottom)*factor;
    if(w<1 || w>1000 || h<1 || h>1000) return;
    _sliceView.left=cx-w*fx; _sliceView.right=cx+w*(1-fx); _sliceView.bottom=cy-h*(1-fy); _sliceView.top=cy+h*fy; _applySliceView();
  }, {passive:false});
  // Drag pan (mouse + touch via Pointer Events), preserving click picking for small drags.
  var _drag=null;
  renderer.domElement.addEventListener('pointerdown', function(e){ _drag={x:e.clientX, y:e.clientY, left:_sliceView.left, right:_sliceView.right, top:_sliceView.top, bottom:_sliceView.bottom, moved:0}; });
  renderer.domElement.addEventListener('pointermove', function(e){
    if(!_drag) return;
    var r=renderer.domElement.getBoundingClientRect();
    var dx=(e.clientX-_drag.x)/r.width*(_sliceView.right-_sliceView.left);
    var dy=(e.clientY-_drag.y)/r.height*(_sliceView.top-_sliceView.bottom);
    _drag.moved=Math.max(_drag.moved, Math.hypot(e.clientX-_drag.x, e.clientY-_drag.y));
    _sliceView.left=_drag.left-dx; _sliceView.right=_drag.right-dx; _sliceView.top=_drag.top-dy; _sliceView.bottom=_drag.bottom-dy; _applySliceView();
  });
  renderer.domElement.addEventListener('pointerup', function(e){ window.__sliceLastDragMoved=_drag?_drag.moved:0; _drag=null; });
  renderer.domElement.addEventListener('pointerleave', function(){ _drag=null; });
  var _rbtn=document.getElementById('reset-slice-view'); if(_rbtn && ! _rbtn.dataset.bound){ _rbtn.dataset.bound='1'; _rbtn.addEventListener('click', _sliceResetView); }
  window.__slicePanZoom = { getView:function(){return _sliceView;}, reset:_sliceResetView, setView:function(v){ _sliceView.left=v.left; _sliceView.right=v.right; _sliceView.top=v.top; _sliceView.bottom=v.bottom; _applySliceView(); } };
  window.addEventListener('resize', function(){ var nw=wrap.clientWidth||900, nh=wrap.clientHeight||360; if(nw && nh){ renderer.setSize(nw, nh); var aspect=nw/nh; var hspan=_sliceView.right-_sliceView.left, vspan=_sliceView.top-_sliceView.bottom; var v2=Math.max(vspan, hspan/aspect), h2=v2*aspect; var cx=(_sliceView.left+_sliceView.right)/2, cy=(_sliceView.top+_sliceView.bottom)/2; _sliceView.left=cx-h2/2; _sliceView.right=cx+h2/2; _sliceView.bottom=cy-v2/2; _sliceView.top=cy+v2/2; _applySliceView(); } });

  function colorOf(c){ try{ return new THREE.Color(c); }catch(e){ return new THREE.Color(0xffffff); } }
  function lineObj(o){
    var geo = new THREE.BufferGeometry().setFromPoints(o.points.map(function(p){ return new THREE.Vector3(p[0], p[1], 0); }));
    var mat = o.dash==='dash' ? new THREE.LineDashedMaterial({color: colorOf(o.color), dashSize:1, gapSize:1}) : new THREE.LineBasicMaterial({color: colorOf(o.color)});
    var line = new THREE.Line(geo, mat); if(o.dash==='dash') line.computeLineDistances();
    line.userData={name:o.name}; if(o.name==='velocity_2d') velLine2d=line; return line;
  }
  function fillObj(o){
    var pts = o.points; var cx=0, cy=0; pts.forEach(function(p){ cx+=p[0]; cy+=p[1]; }); cx/=pts.length; cy/=pts.length;
    var pos=[cx,cy,0]; var idx=[];
    for(var i=0;i<pts.length;i++){ pos.push(pts[i][0], pts[i][1], 0); }
    for(var i=0;i<pts.length;i++){ var a=0, b=1+i, c=1+((i+1)%pts.length); idx.push(a,b,c); }
    var geo=new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pos,3)); geo.setIndex(idx); geo.computeVertexNormals();
    return new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color: colorOf(o.color), transparent:true, opacity:o.opacity, side:THREE.DoubleSide}));
  }
  function textSprite(text, x, y){
    var cv=document.createElement('canvas'); cv.width=256; cv.height=48;
    var ctx=cv.getContext('2d'); ctx.fillStyle='#8fd7ff'; ctx.font='28px monospace'; ctx.fillText(text, 8, 34);
    var tex=new THREE.CanvasTexture(cv); var spr=new THREE.Sprite(new THREE.SpriteMaterial({map:tex, transparent:true}));
    spr.scale.set(8, 1.5, 1); spr.position.set(x, y, 0.1); return spr;
  }
  var pickables=[], nowMarker=null, velLine2d=null;
  var sliceGroups={}; function sliceGroupFor(layer){ if(!sliceGroups[layer]){ sliceGroups[layer]=new THREE.Group(); sliceGroups[layer].name=layer; scene.add(sliceGroups[layer]); } return sliceGroups[layer]; }
  payload.objects.forEach(function(o){
    var sg=sliceGroupFor(o.layer||o.name);
    if(o.type==='fill') sg.add(fillObj(o));
    else if(o.type==='line') sg.add(lineObj(o));
    else if(o.type==='points'){
      // Small white sphere markers only (no big THREE.Points dots): one
      // sphere per projected point, radius scaled by range via o.size.
      var radius=Math.max(0.03, (o.size||1)/10);
      o.points.forEach(function(pt, pi){
        var mesh=new THREE.Mesh(new THREE.SphereGeometry(radius,12,8), new THREE.MeshBasicMaterial({color:0xffffff}));
        mesh.position.set(pt[0], pt[1], 0);
        mesh.userData={name:o.name, customdata:(o.customdata&&o.customdata[pi])||null, index:pi};
        sg.add(mesh); pickables.push(mesh);
      });
    } else if(o.type==='marker'){
      var mesh=new THREE.Mesh(new THREE.SphereGeometry(Math.max(0.03,(o.size||1)/10),16,12), new THREE.MeshBasicMaterial({color: colorOf(o.color)}));
      mesh.position.set(o.point[0], o.point[1], 0); mesh.userData={name:o.name, text:o.text};
      sg.add(mesh); pickables.push(mesh); if(o.name==='NOW_2d') nowMarker=mesh;
    }
  });
  (payload.labels||[]).forEach(function(l){ scene.add(textSprite(l.text, l.position[0], l.position[1])); });
  // Characteristic-point labels (n, V, Bz, regime) next to their markers.
  (payload.characteristic_points||[]).forEach(function(cp){ if(cp.point && cp.name){ var lbl=cp.name+': n='+(cp.n_cm3===null||cp.n_cm3===undefined?'—':cp.n_cm3)+' V='+(cp.v_kms===null||cp.v_kms===undefined?'—':cp.v_kms)+' Bz='+(cp.bz_nt===undefined?'—':cp.bz_nt)+' '+cp.regime; scene.add(textSprite(lbl, cp.point[0]+0.6, cp.point[1]+0.6)); } });
  window.__threejsSliceScene = scene; window.__threejsSliceRenderer = renderer;
  window.__threejsSliceGroups = sliceGroups;
  window.threejsSetSliceLayer = function(layer, visible){ var key=layer; if(key==='dipole_axis') key='dipole'; if(key==='field_lines') key='field_line'; var g=sliceGroups[key]; if(g) g.visible=!!visible; };
  if(window.__layerState){ Object.keys(window.__layerState).forEach(function(k){ window.threejsSetSliceLayer(k, window.__layerState[k]); }); }
  window.threejsSliceUpdateNow = function(idx){
    var proj=payload.orbit_projection_points||[]; if(!proj.length||!Number.isInteger(idx)) return;
    var i=Math.max(0, Math.min(proj.length-1, idx));
    var q=proj[i];
    if(nowMarker) nowMarker.position.set(q[0], q[1], 0);
    // Velocity vector (2D): remove static initial line and previous rebuild,
    // then draw the projected velocity for the scrubbed point only.
    if(velLine2d){ if(velLine2d.parent) velLine2d.parent.remove(velLine2d); else scene.remove(velLine2d); velLine2d=null; }
    var old=scene.getObjectByName('threejs-velocity-2d'); if(old && old.parent) old.parent.remove(old);
    var orb=payload.orbit_points||[]; var p=orb[i];
    if(p && p.velocity_gsm_kms){
      var axIdx={'x':0,'y':1,'z':2};
      var hi=axIdx[payload.horiz], vi=axIdx[payload.vert], s=0.05;
      var v=p.velocity_gsm_kms;
      var line=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(q[0],q[1],0),
        new THREE.Vector3(q[0]+v[hi]*s, q[1]+v[vi]*s, 0)]),
        new THREE.LineBasicMaterial({color:0xff5a5a}));
      line.name='threejs-velocity-2d'; (sliceGroups['orbit']||scene).add(line);
    }
  };
  // NOTE: nowMarker is in plane coords; update via projected payload points if available.
  window.setSlicePlane = function(mode){
    var wrap2=document.getElementById('slice3d-wrap'); if(wrap2) wrap2.style.display = mode==='3d' ? 'none' : '';
  };
  var ray=new THREE.Raycaster(), mouse=new THREE.Vector2();
  renderer.domElement.addEventListener('click', function(e){
    if(window.__sliceLastDragMoved && window.__sliceLastDragMoved>5) return;
    var r=renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX-r.left)/r.width)*2-1, -((e.clientY-r.top)/r.height)*2+1);
    ray.setFromCamera(mouse, cam);
    var hits=ray.intersectObjects(pickables);
    if(hits.length && hits[0].object.userData.customdata && window.update){
      window.update(Number(hits[0].object.userData.customdata[0]));
    }
  });
  window.rebuildThreejsSlice = function(newPayload){ window.__threejsSlicePayload = newPayload; };
  window.__threejsSliceGeneration = window.__threejsSliceGeneration || 0; var _sliceGeneration = window.__threejsSliceGeneration; function animate(){ if(window.__threejsSliceGeneration !== _sliceGeneration) return; requestAnimationFrame(animate); renderer.render(scene, cam); } animate();
})();
"""

def build_threejs_slice_html(plane="xz", data=None, orbit=None, libration_point_gsm=None, instance="", **kw):
    payload = build_threejs_slice(plane, data=data, orbit=orbit, libration_point_gsm=libration_point_gsm, **kw)
    # DOM fallback labels/zone fills so axis labels and zone colours are present
    # in the HTML (the WebGL sprites render the same labels at runtime).
    # rgba(79,195,247,...) = bow-shock/solar-wind fill, rgba(47,214,126,...) = magnetosphere fill.
    ax = PLANE_AXES[plane]
    # DOM fallback: aspect-preserving SVG with zone fills, axis labels,
    # and a strong plasma-sheet tail band (x in [-20,-8], -X arrow).
    # viewBox 900x360 (450,180 centre); horiz axis maps left->right.
    _cp_svg = ''.join(f'<text x="{10}" y="{20+idx*14}" fill="#ffd166" font-size="11">{_pt.get("name")}: n={_pt.get("n_cm3")} V={_pt.get("v_kms")} Bz={_pt.get("bz_nt")} {_pt.get("regime")}</text>' for idx, _pt in enumerate(payload.get("characteristic_points") or []))
    svg = ('<svg aria-hidden="true" viewBox="0 0 900 360" preserveAspectRatio="xMidYMid meet" '
           'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none">'
           '<defs><marker id="tail-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
           '<path d="M0,0 L8,4 L0,8 Z" fill="#ff8c1a"/></marker></defs>'
           '<rect x="0" y="0" width="900" height="360" fill="rgba(79,195,247,0.06)"/>'
           '<rect x="0" y="0" width="450" height="360" fill="rgba(47,214,126,0.10)"/>'
           '<rect x="250" y="170" width="120" height="20" fill="rgba(255,90,90,0.55)" stroke="#ff5a5a" stroke-width="1.5" stroke-dasharray="5 3"/>'
           '<line x1="370" y1="180" x2="250" y2="180" stroke="#ff8c1a" stroke-width="2" marker-end="url(#tail-arrow)"/>'
           '<text x="250" y="160" fill="#ff8c1a">tail toward -X</text>'
           '<text x="250" y="340" fill="#ff8c1a">tail toward -X</text>'
           f'<text x="2" y="14" fill="#8fd7ff" font-size="12">{ax["horiz_label"]}</text>'
           f'<text x="898" y="14" fill="#8fd7ff" font-size="12" text-anchor="end">{ax["horiz_label"]}</text>'
           f'<text x="2" y="358" fill="#8fd7ff" font-size="12">{ax["vert_label"]}</text>'
           f'<text x="898" y="358" fill="#8fd7ff" font-size="12" text-anchor="end">{ax["vert_label"]}</text></svg>')
    script = THREEJS_SLICE_SCRIPT
    if instance:
        # Instance-scoped DOM ids / globals so several planes can render at
        # once (Tab 2 large screen) without clobbering the single Tab-1 slice.
        for a, b in [("__threejsSliceScript", "__threejsSliceScript_" + instance),
                      ("__threejsSliceRenderer", "__threejsSliceRenderer_" + instance),
                      ("__threejsSlicePayload", "__threejsSlicePayload_" + instance),
                      ("__threejsSliceScene", "__threejsSliceScene_" + instance),
                      ("__threejsSliceCamera", "__threejsSliceCamera_" + instance),
                      ("__threejsSliceGroups", "__threejsSliceGroups_" + instance),
                      ("__threejsSliceGeneration", "__threejsSliceGeneration_" + instance),
                      ("__threejsSliceView", "__threejsSliceView_" + instance),
                      ("__threejsSliceControls", "__threejsSliceControls_" + instance),
                      ("threejsSliceUpdateNow", "threejsSliceUpdateNow_" + instance),
                      ("threejsSetSliceLayer", "threejsSetSliceLayer_" + instance),
                      ("rebuildThreejsSlice", "rebuildThreejsSlice_" + instance),
                      ("setSlicePlane", "setSlicePlane_" + instance),
                      ("resetSlice", "resetSlice_" + instance),
                      ("reset2dView", "reset2dView_" + instance),
                      ("resetSliceView", "resetSliceView_" + instance),
                      ("threejsResetSliceView", "threejsResetSliceView_" + instance),
                      ("__sliceLastDragMoved", "__sliceLastDragMoved_" + instance),
                      ("__slicePanZoom", "__slicePanZoom_" + instance),
                      ("'slice3d-wrap'", f"'slice3d-wrap-{instance}'"),
                      ("'slice3d-data'", f"'slice3d-data-{instance}'"),
                      ("'slice3d-canvas'", f"'slice3d-canvas-{instance}'"),
                      ("'reset-slice-view'", f"'reset-slice-view-{instance}'"),
                      ("'reset-slice-view'", f"'reset-slice-view-{instance}'")]:
            script = script.replace(a, b)
    _suffix = f"-{instance}" if instance else ""
    return (f'<div id="slice3d-wrap{_suffix}" class="slice3d-wrap" style="width:100%;height:100%;min-height:300px;position:relative">'
            f'<button id="reset-slice-view{_suffix}" type="button" title="Reset view" style="position:absolute;top:8px;right:8px;z-index:10">Reset view</button>'
            + svg +
            f'<script type="application/json" id="{"slice3d-data-" + instance if instance else "slice3d-data"}">{json.dumps(payload)}</script>'
            f'<script>{LOCAL_THREE_JS}</script>'
            f'<script>{script}</script></div>')
