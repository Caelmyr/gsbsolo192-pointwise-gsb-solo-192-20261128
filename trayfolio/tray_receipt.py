"""Native loading routes, slot intersections and separately captured lid trials."""
from collections import deque

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import along_line, image_points, rectangle
from .values import InputError, integer, mapping, member, sequence, text_value


SLOTS = ("A", "B", "C")
SITES = ("rear", "front", "mouth_B", "mouth_C")
MOUTH_SITES = ("mouth_B", "mouth_C")
PROFILES = ("full", "maintenance")
POSES = ("left", "right")
CONTACT_SITES = ("rear", "front")


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width - 1)
    top = integer(top, "Original top", 0, height - 1)
    right = integer(right, "Original right", left, width - 1)
    bottom = integer(bottom, "Original bottom", top, height - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same tray detector raster and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same calibrated tray spacing in both captures.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def coverage(scope, observed):
    return {"window_pixels": int(scope.sum()), "observed_pixels": int(observed.sum()),
            "original_coverage": share(observed.sum(), scope.sum())}


def native_pixel(frame, light, x, y):
    valid = bool(frame.valid[y,x])
    return {"x": x, "y": y, "original": valid,
            "rgb": frame.rgb[y,x].astype(int).tolist() if valid else None,
            "linear_light": float(light[y,x]) if valid else None}


def inside(points, box):
    l,t,r,b = box
    return (points[:,0]>=l)&(points[:,0]<=r)&(points[:,1]>=t)&(points[:,1]<=b)


def defaults(bounds):
    left, top, right, bottom = bounds
    width,height=right-left,bottom-top
    x={a:round(left+width*p) for a,p in (("B",.29),("A",.48),("C",.67))}
    inner_y=round(top+height*.58)
    door_y=round(top+height*.89)
    delta=max(1,round(width*.024))
    boxes={k:[u-delta,inner_y-delta,u+delta,inner_y+delta] for k,u in x.items()}
    def at(k,y):
        return [x[k],y]
    routes=[
        {"name":"A via B","part":"A","points":[at("B",door_y),at("B",inner_y),at("A",inner_y)]},
        {"name":"A via C","part":"A","points":[at("C",door_y),at("C",inner_y),at("A",inner_y)]},
        {"name":"B via A","part":"B","points":[at("A",door_y),at("A",inner_y),at("B",inner_y)]},
        {"name":"C direct","part":"C","points":[at("C",door_y),at("C",inner_y)]},
    ]
    columns=[round(left+width*p) for p in (.29,.67)]
    rows=[round(top+height*p) for p in (.20,.33,.68,.82)]
    contacts={site:[[v,y] for v in columns] for site,y in zip(SITES,rows)}
    return boxes,routes,contacts


def slot_rows(frame,bounds,params,default):
    areas=mapping(params.get("slot_boxes",default),"Named original tray slots")
    if set(areas)!=set(SLOTS):
        raise InputError("Register original slots A, B and C.")
    result={}
    for name,rect in areas.items():
        box=checked_box(frame,rect)
        if not inside(np.asarray([box[:2],box[2:]]),bounds).all():
            raise InputError("Keep each slot in the recorded tray area.")
        result[name]=box
    return result


def route_rows(frame, bounds, boxes, raw):
    output=[]
    for item in sequence(raw,"Measured route list",1,8):
        record=mapping(item,"Measured route")
        name=text_value(record.get("name"),"Route label",40)
        part=record.get("part")
        if part not in boxes:
            raise InputError("Give each real route its target slot.")
        path=image_points(record.get("points"),frame.shape,"Original route polyline",2,5)
        if not inside(path,bounds).all() or not inside(path[-1:],boxes[part]).all():
            raise InputError("Keep each route in the original tray with its last point in the destination.")
        points=along_line(path,.5,frame.metadata.mm_per_pixel).pixels
        pixels=np.rint(points).astype(int)
        output.append({"name":name,"part":part,"points":path.tolist(),
                       "crossed_other_slots":[k for k,box in boxes.items() if k!=part and inside(points,box).any()],
                       "path_fully_observed":bool(frame.valid[pixels[:,1],pixels[:,0]].all())})
    if len({row["name"] for row in output})!=len(output):
        raise InputError("Use a unique label for every actual route.")
    return output


def witness_sites(frame,bounds,raw):
    rows=mapping(raw,"Registered lid-pad and door witnesses")
    if set(rows)!=set(SITES):
        raise InputError("Give the two support pads and both route mouth sites.")
    out={}
    for site in SITES:
        parsed=np.rint(image_points(rows[site],frame.shape,"Original left/right witness sites",2,2)).astype(int)
        if not inside(parsed,bounds).all():
            raise InputError("Use native trial marks inside the registered tray area.")
        out[site]=parsed.tolist()
    if len({tuple(p) for pair in out.values() for p in pair})!=8:
        raise InputError("Use distinct native sites for all inspected marks.")
    return out


def _step(route):
    """One executable ledger move; crossed slots must be empty when it runs."""
    return {"route":route["name"],"part":route["part"],
            "crossed_other_slots":list(route["crossed_other_slots"]),
            "path_fully_observed":route["path_fully_observed"]}


def _search_loading(available, targets, prerequisite):
    """Breadth-first search for the shortest ordered run of clear-lane moves."""
    frontier=deque([(frozenset(), [])])
    seen={frozenset()}
    while frontier:
        occupied, sequence = frontier.popleft()
        if occupied == targets:
            return sequence
        for route in available:
            part = route["part"]
            if part in occupied or part not in targets:
                continue
            if prerequisite(route, occupied):
                continue
            state = occupied | {part}
            if state in seen:
                continue
            seen.add(state)
            frontier.append((state, sequence + [_step(route)]))
    return None


def _loading_sequence(routes, targets, occupied):
    """Shortest clear-lane loading order, given the slots already filled."""
    blocked = lambda route, filled: any(slot in filled for slot in route["crossed_other_slots"])
    return _search_loading(routes, frozenset(targets), blocked)


def full_loading_plan(routes):
    """Every part placed in its own slot; every traversed slot is empty at the time."""
    all_parts = {route["part"] for route in routes}
    if all_parts != set(SLOTS):
        return {"profile":"full","achievable":False,
                "reason":"A measured route to each fixed slot A, B and C is required.",
                "occupied_slots":[],"loading_sequence":[], "steps": 0}
    sequence = _loading_sequence(routes, SLOTS, frozenset())
    if sequence is None:
        return {"profile":"full","achievable":False,
                "reason":"No ordering keeps every crossed slot empty while filling A, B and C.",
                "occupied_slots":[],"loading_sequence":[], "steps": 0}
    return {"profile":"full","achievable":True,"reason":"All three parts can be loaded in order.",
            "occupied_slots":list(SLOTS),"loading_sequence":sequence,"steps":len(sequence)}


def _entrance_column(route):
    return int(round(route["points"][0][0]))


def _maintenance_variant(routes, a_route, contacts, site):
    """Largest final load from which A is directly extractable through this marked mouth."""
    columns = [point[0] for point in contacts[site]]
    lane = min(columns, key=lambda value: abs(value - _entrance_column(a_route)))
    pose = POSES[columns.index(lane)]
    crossing = set(a_route["crossed_other_slots"])
    others = [route for route in routes if route["part"] != "A"]
    best = None
    # Try the largest final loads first; A's extraction lane must end empty.
    for size in range(len(SLOTS) - 1, 0, -1):
        for kept in _subsets(tuple(slot for slot in SLOTS if slot != "A"), size):
            if crossing & set(kept):
                continue
            targets = ("A",) + tuple(sorted(kept))
            sequence = _loading_sequence(others + [a_route], targets, frozenset())
            if sequence is None:
                continue
            record = {
                "profile":"maintenance","achievable":True,
                "maintenance_mouth":site,"extraction_route":a_route["name"],
                "extraction_lane_pose":pose,"extraction_entrance_x":lane,
                "extraction_crossed_slots":sorted(crossing),
                "reason":"A is directly removable through the marked mouth; the other loaded parts stay in place.",
                "occupied_slots":list(targets),"loading_sequence":sequence,
                "steps":len(sequence),"loaded_parts":len(targets),
            }
            if best is None or record["loaded_parts"] > best["loaded_parts"]:
                best = record
        if best is not None:
            break
    if best is None:
        best = {"profile":"maintenance","achievable":True,
                "maintenance_mouth":site,"extraction_route":a_route["name"],
                "extraction_lane_pose":pose,"extraction_entrance_x":lane,
                "extraction_crossed_slots":sorted(crossing),
                "reason":"Only A can be loaded while keeping the marked extraction mouth directly open.",
                "occupied_slots":["A"],"loading_sequence":[_step(a_route)],
                "steps":1,"loaded_parts":1}
    return best


def _subsets(items, size):
    if size == 0:
        yield ()
        return
    for index in range(len(items) - size + 1):
        for rest in _subsets(items[index + 1:], size - 1):
            yield (items[index],) + rest


def maintenance_plans(routes, contacts):
    """Maximise loaded parts while A stays directly extractable through each marked mouth."""
    a_routes = [route for route in routes if route["part"] == "A"]
    plans = []
    for site in MOUTH_SITES:
        best = None
        for a_route in a_routes:
            record = _maintenance_variant(routes, a_route, contacts, site)
            if best is None or record["loaded_parts"] > best["loaded_parts"]:
                best = record
        if best is None:
            best = {"profile":"maintenance","achievable":False,"maintenance_mouth":site,
                    "reason":"Register a measured route into slot A before planning maintenance access.",
                    "occupied_slots":[],"loading_sequence":[],"steps":0,"loaded_parts":0}
        plans.append(best)
    return plans


def adopted_loading(plans, profile, maintenance_mouth):
    profile = member(profile, PROFILES, "Adopted loading profile")
    if profile == "full":
        chosen = next(item for item in plans if item["profile"] == "full")
        if not chosen["achievable"]:
            raise InputError(chosen["reason"])
        return chosen
    mouth = member(maintenance_mouth, MOUTH_SITES, "Saved maintenance mouth")
    chosen = next(item for item in plans if item.get("maintenance_mouth") == mouth)
    if not chosen["achievable"]:
        raise InputError(chosen["reason"])
    return chosen


def loading_ledger(frame,options):
    bounds=box_for(frame,options)
    scope,outline,light,measured=scope_planes(frame,bounds)
    initial,provided,sites=defaults(bounds)
    boxes=slot_rows(frame,bounds,options,initial)
    routes=route_rows(frame,bounds,boxes,options.get("routes",provided))
    contacts=witness_sites(frame,bounds,options.get("witness_sites",sites))
    label=text_value(options.get("worksheet_label","Tray layout"),"Layout note",60)
    adopted_profile=options.get("adopted_profile","full")
    maintenance_mouth=options.get("maintenance_mouth","mouth_B")
    full_plan=full_loading_plan(routes)
    service_plans=maintenance_plans(routes,contacts)
    plans=[full_plan]+service_plans
    adopted=adopted_loading(plans,adopted_profile,maintenance_mouth)
    selection=np.zeros(frame.shape,dtype=bool)
    for box in boxes.values():
        region,_=box_members(frame.shape,box)
        selection|=region&measured
    guidance={
        "worksheet_label":label,"bounds_xyxy":bounds,"grid":list(frame.shape),
        "orientation":frame.metadata.orientation,"source_scale_mm":frame.metadata.mm_per_pixel,
        "slots":boxes,"all_observed_route_records":routes,"witness_sites":contacts,
        "loading_plans":plans,"adopted_profile":adopted["profile"],
        "adopted_plan":adopted,
    }
    if adopted["profile"]=="maintenance":
        guidance["maintenance_mouth"]=adopted["maintenance_mouth"]
    return {
        "title":"Tray loading ledger","annotation":outline,"route_records":routes,"slots":boxes,
        "loading_plans":plans,"adopted_profile":adopted["profile"],"adopted_plan":adopted,
        "statistics":{**coverage(scope,measured),"marked_slots":len(boxes),"registered_routes":len(routes),
                      "full_load_possible":full_plan["achievable"],
                      "maintenance_max_parts":max(plan["loaded_parts"] for plan in service_plans)},
        "guidance":guidance,
        "legend":"Records each independent traced route, destination and actual original slot crossings, "
                 "with the full-load order and the maximum maintenance-loading plan through each marked mouth.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":selection,"uncertain":scope&~measured}


def _mark_lookup(marks):
    return {
        row["site"]: {cell["placement"]: cell for cell in row["marks"]}
        for row in marks
    }


def _pose_verdict(lookup, pose, required_sites, lane_pose):
    """One lid trial position judged only from its own native reads."""
    checks = []
    for site in required_sites:
        cell = lookup[site][pose]
        checks.append({"site": site, "placement": pose, "active": cell["active"],
                       "original": cell["original"], "rgb": cell["rgb"]})
    if any(cell["active"] is False for cell in checks):
        verdict = "excluded"
    elif any(cell["active"] is None for cell in checks):
        verdict = "pending"
    else:
        verdict = "pass"
    return {"placement": pose, "lane_for_saved_extraction": pose == lane_pose,
            "required_sites": required_sites, "checks": checks, "verdict": verdict}


def lid_receipt(frame, options):
    guide=options.get("tray_finding")
    if guide:
        if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
            raise InputError("Choose the same original lid detector grid.")
        if abs(float(guide.get("source_scale_mm",0))/frame.metadata.mm_per_pixel-1)>.005:
            raise InputError("Use the pixel spacing of the saved tray.")
    bounds=checked_box(frame,guide["bounds_xyxy"]) if guide else box_for(frame,options)
    scope,outline,light,measured=scope_planes(frame,bounds)
    _,_,default_sites=defaults(bounds)
    points=witness_sites(frame,bounds,(guide or options).get("witness_sites",default_sites))
    threshold=integer(options.get("witness_green_gap",60),"Actual witness green separation",1,240)
    marks=[]
    selection=np.zeros(frame.shape,dtype=bool)
    for place, sites in points.items():
        cells=[]
        for pose,(x,y) in zip(POSES,sites):
            pix=native_pixel(frame,light,x,y)
            rgb=pix["rgb"]
            active=rgb[1]-max(rgb[0],rgb[2])>=threshold if rgb else None
            cells.append({**pix,"placement":pose,"active":active})
            selection[y,x]=active is True
        marks.append({"site":place,"marks":cells})
    profile = guide.get("adopted_profile") if guide else None
    adopted = guide.get("adopted_plan") if guide else None
    required_sites = list(CONTACT_SITES)
    lane_pose = None
    maintenance_mouth = None
    if profile == "maintenance":
        maintenance_mouth = adopted.get("maintenance_mouth")
        if maintenance_mouth not in points:
            raise InputError("The saved maintenance mouth is not among the registered witness sites.")
        lane_pose = adopted.get("extraction_lane_pose")
        if lane_pose not in POSES:
            raise InputError("The saved maintenance plan does not name a valid extraction lane.")
        required_sites.append(maintenance_mouth)
    lookup=_mark_lookup(marks)
    evaluations=[_pose_verdict(lookup,pose,required_sites,lane_pose) for pose in POSES]
    passing=[row for row in evaluations if row["verdict"]=="pass"]
    if profile is None:
        decision={"usable":None,"status":"unbound",
                  "reason":"Open a saved Tray loading ledger to bind the lid decision to its actual profile."}
    elif passing:
        chosen=passing[0]
        if profile == "maintenance" and not chosen["lane_for_saved_extraction"]:
            decision={"usable":False,"status":"excluded",
                      "reason":f"The open reads do not sit on the saved {adopted['extraction_route']} lane."}
        else:
            detail = ("rear and front support contacts and the "
                      f"{maintenance_mouth} maintenance mouth read live") if profile == "maintenance" \
                     else "rear and front support contacts both read live"
            decision={"usable":True,"status":"pass","selected_placement":chosen["placement"],
                      "required_sites":required_sites,
                      "reason":f"The {chosen['placement']} lid position has actual {detail}."}
    elif any(row["verdict"]=="pending" for row in evaluations):
        decision={"usable":False,"status":"pending",
                  "reason":"No position passes yet; required native marks are unmeasured, so the lid position remains to be evidenced."}
    else:
        decision={"usable":False,"status":"excluded",
                  "reason":"Both lid positions are excluded by their own native reads at the required sites."}
    return {
        "title":"Lid contact receipt","annotation":outline,"native_witness_marks":marks,
        "pose_evaluations":evaluations,"bound_profile":profile,
        "maintenance_mouth":maintenance_mouth,"decision":decision,
        "statistics":{**coverage(scope,measured),"actual_marks_read":sum(v["original"] for row in marks for v in row["marks"]),
                      "active_per_site":{row["site"]:sum(v["active"] is True for v in row["marks"]) for row in marks}},
        "legend":"Reads the separately recorded contact witnesses for left and right dock placement; "
                 "each pose is judged on its own marks without combining the two trial positions.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":selection,"uncertain":scope&~measured}


def native_contact_row(frame,options):
    bounds=box_for(frame,options)
    left,top,right,bottom=bounds
    y=integer(options.get("row",(top+bottom)//2),"Original receipt row",top,bottom)
    scope,outline,light,measured=scope_planes(frame,[left,y,right,y])
    return {
        "title":"Native lid contact row","annotation":outline,"statistics":coverage(scope,measured),
        "profile":[native_pixel(frame,light,x,y) for x in range(left,right+1)],
        "legend":"Displays original witness pixels without replacing unmeasured positions.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":measured,"uncertain":scope&~measured}
