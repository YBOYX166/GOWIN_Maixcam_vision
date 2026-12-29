"""Issue #2, native OSV8, one operator-confirmed physical object at a time.

The only network action is a local UDP receive during the 'collect' command.
No legacy directory, private holdout, browser, serial port or programmer.
"""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT/"same_rig"), str(KIT)]
import field
import rig_audit
import pose_advice
from rig_audit import need, finite, cv2, np
from stereo_source import burst_metadata, write_png

DATA = KIT / "handoff_logs/v20"
STEPS = ("00_empty","01_pose","02_pose","03_pose")
TIERS = (500,1000,2000,3000)
MARK = "PG200-V20-OSV8-TRIAD"
LIGHT = ("normal","bright","dim")
SURFACE = ("textured_carton","plain_carton","white","dark","gloss")


def plain(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def setup(code, tier, h, r, first, second, light, material, fit):
    need(re.fullmatch("[A-Za-z0-9_-]{1,24}",code) and "blind" not in code.lower(),
         "实物代号限英文字母、数字、横线或下划线")
    need(tier in TIERS and material in SURFACE and light in LIGHT,"档位、外观或光照无效")
    need(all(finite(x) and x>5 for x in (h,r,*first,*second)) and len(first)==len(second)==3,
         "请填写毫米数，不要填厘米或估算值")
    need(first[0]>=first[1] and second[0]>=second[1], "底面较长边在前，高度始终填最后")
    need(all(abs(a-b)<=2. for a,b in zip(first,second)), "两次尺量相差超过 2 mm，请检查盖沿和方向后复量")
    l,w,height = [(a+b)*.5 for a,b in zip(first,second)]
    dist = math.hypot(r,h-height/2.)
    need(.75*tier <= dist <= 1.25*tier, "实测中心距和档位差异过大，核对单位或改选距离档")
    return dict(schema=MARK, item=code, tier_mm=tier, h_mm=h, r_mm=r,
                first=list(first), second=list(second), dims_mm=[l,w,height], range_mm=dist,
                light=light, material=material, fit_sha256=fit)


def angle_ok(value, previous):
    need(finite(value) and 0 < abs(value) < 90., "宽面朝前为 0°，请露出宽窄两面，按实际角度填写")
    need(all(value*x>0 and abs(value)>=abs(x)+15 for x in previous),
         "保持同方向转动，每次比此前至少多转 15°，不可用镜像视角代替")


# Field prompts only. Never write a target, derived projection or template
# into the observations. Existing metadata and review criteria stay valid.
VIEWS = (32, 52, 72)


def parse_turn(raw, length):
    words = raw.strip().split()
    if not words or words[0].lower() != "xy":
        return float(raw)
    need(len(words) == 3, "请填 xy 横向间距 前后差，两个数都是毫米")
    x, y = (float(s) for s in words[1:])
    need(finite(x) and finite(y) and x > 0 and y != 0, "横向间距填正数，右端更远时前后差填正数")
    # Gross transcription check only. The angle is from two tape readings
    # on one ground edge, never from the nominal recommendation.
    need(abs(math.hypot(x, y)-length) <= max(5., .02*length),
         "两个分量合成后与实量底长不符，请核对同一长边的两个端点和毫米单位")
    return math.degrees(math.atan2(y, x))


def read_yaw(p, angles):
    i = len(angles)
    remaining = 2-i
    low = abs(angles[-1])+15. if i else 0.
    high = 90.-15.*remaining
    need(low < high, "上次总角度太大，余下姿态无法相隔 15°。保留原件，另开一套。")
    print(f"姿态 {i+1}/3　{p['item']} 箱底中心固定。宽面正对记 0°，填从零起算的实际总角度。")
    print("站在双摄后看同一条长底边，右端更远填正，左端更远填负。")
    if p["tier_mm"] in (1000, 2000) and low <= VIEWS[i] < high:
        goal = VIEWS[i]
        sign = ("+" if angles[-1]>0 else "−") if angles else "±"
        print(f"本次建议 {sign}{goal}°。两眼都要看清宽窄两面，四边留空。")
    else:
        print("按两眼实际取景选角，露出两面，四边留空。")
    if i:
        print(f"延续上次 {angles[-1]:+.2f}° 的方向，角度绝对值至少 {low:.2f}°。")
    if remaining:
        print(f"为后续转动留空间，绝对值需小于 {high:g}°。")
    length = p["dims_mm"][0]
    print("可直接填角度。若用卷尺，输入 xy 横向间距 前后差，量同一长边两端，单位毫米。")
    while True:
        raw = input("实测角度或 xy 两个分量 > ")
        try:
            a = parse_turn(raw, length)
            angle_ok(a, angles)
            need(abs(a) < high, "这次角度太大，剩余姿态无法相隔 15°")
        except ValueError as exc:
            print("请核对读数。", exc)
            continue
        if raw.lstrip().lower().startswith("xy"):
            print(f"按尺量换算为 {a:+.2f}°，只记录角度。")
            if input("确认远端和角度正确请按 Y，其他键重新填 > ").strip().lower() != "y":
                continue
        return a


def analyze(frames):
    need(len(frames)==8 and all(f["source"]=="osv8" and f["rows"]==480 for f in frames),
         "只接受 OSV8 八对完整原图")
    origin=burst_metadata(frames,"osv8",False)
    pairs,quality=[],[]
    for eye in ("cam1","cam2"):
        x=np.stack([f[eye] for f in frames])
        need(x.shape==(8,480,640) and x.dtype==np.uint8,"图像规格异常")
        need(len({sha256(z).digest() for z in x})==8,"存在重复的单眼曝光")
        y=x.astype("f")
        avg=np.rint(y.mean(axis=0)).astype("u1")
        delta=np.abs(y[1:]-y[0])
        motion=float(delta.mean(axis=(1,2)).max())
        patch=float(delta.reshape(7,6,80,8,80).mean((2,4)).max())
        need(motion<=2.5 and patch<=10.,"局部或整体有移动，请撤手并等待背景静止")
        bright=float(np.mean(avg>=250))
        mean=float(avg.mean())
        need(33<=mean<=225 and bright<=.15,"光线太暗或过曝，请检查两眼亮度")
        quality.append(dict(mean=mean,clipped_fraction=bright,global_motion=motion,
                            patch_motion=patch,sharpness=float(cv2.Laplacian(avg,cv2.CV_32F).var())))
        pairs.append((x,avg))
    need(all(not np.array_equal(a,b) for a,b in zip(pairs[0][0],pairs[1][0])),
         "左右眼完全相同，检查接线")
    return origin,pairs,quality


def validate_plan(p, fit):
    expected=setup(p["item"],p["tier_mm"],p["h_mm"],p["r_mm"],p["first"],p["second"],
                   p["light"],p["material"],fit)
    need(expected==p,"计划或标定已改变")


def save(root, config, index, yaw, observations):
    """Exclusive creation. Rejected photos are not written or uploaded."""
    need(root.resolve()==root and root.is_dir(),"目录异常")
    info,pairs,quality=observations
    empty=index==0
    group=root/STEPS[index]
    # The legacy audit uses a positive station range for the empty reference.
    # It is explicitly the intended box setup, not a measurement of the floor.
    desc=dict(timestamp=datetime.now().astimezone().isoformat(),schema=MARK,
              split="empty_ref" if empty else "dev_tune",
              scene_kind="empty_table" if empty else "box", box_id=None if empty else config["item"],
              slot=index,fit_sha256=config["fit_sha256"],width=640,height=480,n_frames=8,
              distance_measured=not empty,dist_tier_mm=config["tier_mm"],dist_true_mm=config["range_mm"],
              distance_role="planned_box_only" if empty else "measured_midpoint_to_center",
              light=config["light"],surface_type=None if empty else config["material"], yaw_deg=yaw,
              ruler_gt_mm=None if empty else dict(zip("LWH",config["dims_mm"])),crc_errors=0,
              quality=quality,motion_diff=round(max(x["global_motion"] for x in quality),4),**info)
    group.mkdir()
    for eye,(x,avg) in zip("LR",pairs):
        for i,im in enumerate(x):
            write_png(group/f"{eye}_{i:02d}.png",im)
        write_png(group/(eye+"_mean8.png"),avg)
    write_png(group/"preview_sidebyside.png",np.hstack([a[1] for a in pairs]))
    plain(group/"meta.json",desc)
    files,_=rig_audit.case(group,empty)
    plain(group/"receipt.json",{name:sha256(data).hexdigest() for name,data in files.items()})


def audit(root, fit, *, partial=False, checked=None):
    need(root.resolve()==root,"路径已改变")
    config=json.loads(rig_audit.payload(root/"plan.json"))
    validate_plan(config,fit)
    angles,signatures=[],set()
    local=[]
    previous=None
    for i,key in enumerate(STEPS):
        group=root/key
        if not group.exists() and partial:
            need(not any((root/p).exists() for p in STEPS[i+1:]),"缺少早期姿态")
            break
        files,detail=rig_audit.case(group,i==0)
        receipt=json.loads(rig_audit.payload(group/"receipt.json"))
        need({k:sha256(v).hexdigest() for k,v in files.items()}==receipt,"组内文件有变化")
        m=json.loads(files["meta.json"])
        need(m["schema"]==MARK and m["slot"]==i and m["fit_sha256"]==fit and
             m["dist_true_mm"]==config["range_mm"] and m["dist_tier_mm"]==config["tier_mm"]
             and m["light"]==config["light"] and m["distance_measured"] is bool(i),
             "组次、尺量或标定不一致")
        if i:
            angle_ok(m["yaw_deg"],angles)
            angles.append(m["yaw_deg"])
            need(config["item"]==m["box_id"] and m["surface_type"]==config["material"] and
                 m["ruler_gt_mm"]==dict(zip("LWH",config["dims_mm"])),"实物与计划不符")
        else:
            need(m["ruler_gt_mm"] is None and m["yaw_deg"] is None,"空场带标签")
        for side in "LR":
            hashes=[receipt[f"{side}_{k:02d}.png"] for k in range(8)]
            need(len(set(hashes))==8 and signatures.isdisjoint(hashes),"重复帧")
            signatures.update(hashes)
        start=detail["frames"][0]
        if previous is not None:
            need(0<(start-previous)%2**32<2**31, "拍摄次序改变，或中途重启了相机")
        previous=detail["frames"][-1]
        if checked is not None:
            local.append(pose_advice.decode_checked(files))
    if checked is not None:
        # No partial callback when any saved receipt or label is invalid.
        checked.extend(local)
    return config,angles,signatures


def totals(parent, fit):
    counts,seen,review,items=Counter(),set(),0,set()
    advice=Counter()
    need(parent.resolve()==parent,"不可使用重定向目录")
    for path in sorted(parent.glob("set_[0-9a-f]*")):
        if not re.fullmatch(r"set_[0-9a-f]{16}",path.name):
            continue
        try:
            checked=[]
            rec,angles,content=audit(path,fit,checked=checked)
            need(len(angles)==3 and seen.isdisjoint(content),"重复或不完整")
            tag=(rec["tier_mm"],rec["item"].casefold())
            seen.update(content)
            items.add(tag)
            counts[rec["tier_mm"]]+=1
        except (KeyError,OSError,TypeError,ValueError,cv2.error):
            review+=1
            continue
        advice[pose_advice.report(checked,sum(counts.values()),rec["tier_mm"])]+=1
    print("VGA · 仅本轮开发样本 · 一套为同一实物的三个角度，另含一组空场")
    for t in TIERS:
        print(f"{t/1000:g} m　完整 {counts[t]} 套　不同实物 {sum(v[0]==t for v in items)} 个")
    print(f"实物组 {sum(counts.values())*3}，空场 {sum(counts.values())}，未完成或待复核 {review} 套。")
    print(f"完整套装的取景预检　未见明显风险 {advice['ok']}　人工核对 {advice['review']}　建议重拍 {advice['retake']}")
    print("取景建议不改变完整套数。请另核实两面清晰度、实物身份、方向和尺量。")
    return counts,review


def read(prompt,parse):
    while True:
        try:
            return parse(input(prompt+" > ").strip())
        except (ValueError,IndexError):
            print("输入有误，请核对数字和单位。")


def choice(labels):
    def pick(x):
        if not x.isdigit() or not 1<=int(x)<=len(labels):
            raise ValueError
        return labels[int(x)-1]
    return pick


def new_plan(fit):
    code=input("同一个实物始终用同一代号，例如 A01 > ").strip()
    tier=read("目标距离档　1 半米　2 一米　3 两米　4 三米",choice(TIERS))
    print("下面全部填毫米。把竖直的边填到最后，外廓包含盖沿。")
    def triple(x):
        a,b,c=map(float,x.split())
        return [a,b,c]
    first=read("底长 底宽 竖高，三个毫米数用空格隔开",triple)
    second=read("再独立尺量一遍，依旧按底长 底宽 竖高",triple)
    h=read("左右镜头连线中点离地高度 h，毫米",float)
    r=read("镜头中点正下方到箱底对角线交点的地面距离 r，毫米",float)
    material=read("外观　1 有字纸箱　2 素色纸箱　3 白盒　4 深色盒　5 亮面盒",choice(SURFACE))
    light=read("光照　1 正常　2 明亮　3 偏暗",choice(LIGHT))
    p=setup(code,tier,h,r,first,second,light,material,fit)
    print("请核对同一实物的平均外尺寸",*p["dims_mm"],"mm，双目到箱心距离 %.1f mm。"%p["range_mm"])
    if input("已用 03 核过双目眼序与对齐，固定相机和照明，确认请输入 OK > ").strip().upper()!="OK":
        raise KeyboardInterrupt
    need(DATA.resolve()==DATA,"目录异常")
    root=DATA/("set_"+uuid4().hex[:16])
    root.mkdir(parents=True)
    plain(root/"plan.json",p)
    return root


def shoot(checked):
    import osv8_source
    print("取景中。两眼都完整、清晰、无人无手时按空格，Esc 退出。先采到内存，按 Y 才保存。")
    window="V20 - CAM1 left / CAM2 right"
    try:
        while True:
            pair=osv8_source.grab(1,3.,False)[0]
            cv2.imshow(window,np.hstack([pair["cam1"],pair["cam2"]]))
            key=cv2.waitKey(10) & 255
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                raise KeyboardInterrupt
            if key==32:
                candidate=analyze(osv8_source.grab(8,8.,False))
                image=np.hstack([a[1] for a in candidate[1]])
                state=pose_advice.before_save(checked,tuple(a[1] for a in candidate[1]))
                status={"empty":"EMPTY", "ok":"VIEW", "review":"CHECK CONSOLE",
                        "retake":"RETAKE ADVISED - CHECK CONSOLE"}[state]
                keys="Y: save     R: retry     " + ("T: new angle     " if checked else "") + "ESC: leave"
                banner=np.zeros((44,1280),np.uint8)
                cv2.putText(banner,status+"     "+keys,
                            (18,29),cv2.FONT_HERSHEY_SIMPLEX,.7,245,2)
                cv2.imshow(window,np.vstack((image,banner)))
                while True:
                    key=cv2.waitKey(50) & 255
                    if key in (ord("y"),ord("Y")):
                        return candidate
                    if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                        raise KeyboardInterrupt
                    if checked and key in (ord("t"),ord("T")):
                        return None  # Re-read actual yaw for this still-unsaved visit.
                    if key in (ord("r"),ord("R")):
                        break
    finally:
        cv2.destroyAllWindows()


def collect(fit):
    need(DATA.resolve()==DATA,"目录异常")
    sets=[p for p in DATA.glob("set_*") if re.fullmatch(r"set_[0-9a-f]{16}",p.name)
          and p.resolve()==p and not (p/STEPS[3]).exists()]
    root=None
    for p in sorted(sets,key=lambda a:a.stat().st_mtime_ns, reverse=True):
        try:
            cfg,angles,_=audit(p,fit,partial=True)
        except (ValueError,TypeError,OSError,KeyError,cv2.error):
            continue
        ans=input(f"上次 {cfg['item']} 已拍 {len(angles)}/3，若仍为同一机位、照明、实物和开机过程，输入 R 继续。回车开新组 > ")
        if ans.strip().upper()=="R":
            root=p
        break
    if root is None:
        root=new_plan(fit)
    while True:
        checked=[]
        p,angles,_=audit(root,fit,partial=True,checked=checked)
        i=1+len(angles) if (root/STEPS[0]).exists() else 0
        if i==4:
            print("已完成一整套。继续另一只实物请重新打开采集入口。")
            totals(DATA,fit)
            return
        if i==0:
            print("第 0 步　取走盒子、尺、人和纸板，保持镜头与箱底标记不动，拍空场。")
            yaw=None
        else:
            yaw=read_yaw(p,angles)
        try:
            observation=shoot(checked)
            if observation is None:
                print("本次没有保存。调整实物后重新填写角度。")
                continue
        except (OSError,ValueError,cv2.error) as exc:
            print("本次未存入，",exc)
            if input("按回车重试，输入 Q 结束 > ").strip().upper()=="Q":
                return
            continue
        save(root,p,i,yaw,observation)
        print("已核验并保存 8 对。")


if __name__=="__main__":
    try:
        cv2.setNumThreads(1)
        cfg,_=field.manifest()
        if sys.argv[1:]==["collect"]:
            collect(cfg["fit_sha256"])
        elif sys.argv[1:]==["check"]:
            totals(DATA,cfg["fit_sha256"])
        else:
            raise ValueError("请选择 collect 或 check")
    except (ValueError,OSError,KeyError,cv2.error) as exc:
        print("未完成，请保留原件。",exc)
        sys.exit(1)
    except (KeyboardInterrupt,EOFError):
        print("已结束。之前确认保存的原件不变。")
