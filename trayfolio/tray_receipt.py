"""Native loading routes, slot intersections and separately captured lid trials."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import along_line, image_points, rectangle
from .values import InputError, integer, mapping, sequence, text_value


SLOTS = ("A", "B", "C")
SITES = ("rear", "front", "mouth_B", "mouth_C")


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


def loading_ledger(frame,options):
    bounds=box_for(frame,options)
    scope,outline,light,measured=scope_planes(frame,bounds)
    initial,provided,sites=defaults(bounds)
    boxes=slot_rows(frame,bounds,options,initial)
    routes=route_rows(frame,bounds,boxes,options.get("routes",provided))
    contacts=witness_sites(frame,bounds,options.get("witness_sites",sites))
    label=text_value(options.get("worksheet_label","Tray layout"),"Layout note",60)
    selection=np.zeros(frame.shape,dtype=bool)
    for box in boxes.values():
        region,_=box_members(frame.shape,box)
        selection|=region&measured
    return {
        "title":"Tray loading ledger","annotation":outline,"route_records":routes,"slots":boxes,
        "statistics":{**coverage(scope,measured),"marked_slots":len(boxes),"registered_routes":len(routes)},
        "guidance":{"worksheet_label":label,"bounds_xyxy":bounds,"grid":list(frame.shape),
                    "orientation":frame.metadata.orientation,"source_scale_mm":frame.metadata.mm_per_pixel,
                    "slots":boxes,"all_observed_route_records":routes,"witness_sites":contacts},
        "legend":"Records each independent traced route, destination and actual original slot crossings.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":selection,"uncertain":scope&~measured}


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
        for pose,(x,y) in zip(("left","right"),sites):
            pix=native_pixel(frame,light,x,y)
            rgb=pix["rgb"]
            active=rgb[1]-max(rgb[0],rgb[2])>=threshold if rgb else None
            cells.append({**pix,"placement":pose,"active":active})
            selection[y,x]=active is True
        marks.append({"site":place,"marks":cells})
    return {
        "title":"Lid contact receipt","annotation":outline,"native_witness_marks":marks,
        "statistics":{**coverage(scope,measured),"actual_marks_read":sum(v["original"] for row in marks for v in row["marks"]),
                      "active_per_site":{row["site"]:sum(v["active"] is True for v in row["marks"]) for row in marks}},
        "legend":"Reads the separately recorded contact witnesses for left and right dock placement.",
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
