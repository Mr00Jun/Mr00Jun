"""
Anny / MakeHuman(MPFB2, CC0) 원본 텍스트 데이터 → 휴대폰용 인체 모델 (public/models/anny_adult.bin + .json)

- 성인(young) 고정, 인종 평균. 형태 타깃: 성별 × 근육 × 체중 (+키, +비율)
- 가중치 = 파일 이름의 각 특성 가중치 곱 (Anny phenotype_blendshape_weights 와 동일한 규칙)
- 좌표: MakeHuman 단위(데시미터), y 위, 얼굴 +z
사용: python scripts/export_anny.py <anny/data/mpfb2 경로> <출력 폴더>
"""
import gzip, json, os, sys
import numpy as np

src, out = sys.argv[1], sys.argv[2]
obj = os.path.join(src, "3dobjs/base.obj")
verts, uvs, faces, group = [], [], [], None
for line in open(obj):
    if line.startswith("v "):
        verts.append([float(x) for x in line.split()[1:4]])
    elif line.startswith("vt "):
        uvs.append([float(x) for x in line.split()[1:3]])
    elif line.startswith("g "):
        group = line.split()[1]
    elif line.startswith("f ") and group == "body":
        idx = [tuple(int(q) - 1 for q in p.split("/")[:2]) for p in line.split()[1:]]
        for i in range(1, len(idx) - 1):
            faces.append([idx[0], idx[i], idx[i + 1]])
V = np.array(verts, np.float32)
UV = np.array(uvs, np.float32)
# 텍스처 좌표(UV) 이음새에서 정점을 나눔: (정점, UV) 쌍마다 새 정점
pairs = {}
F = []
for tri in faces:
    F.append([pairs.setdefault(pv, len(pairs)) for pv in tri])
F = np.array(F, np.int64)
pair_list = sorted(pairs.items(), key=lambda kv: kv[1])
src_v = np.array([pv[0] for pv, _ in pair_list], np.int64)  # 새 정점 → 원본 정점
src_uv = np.array([pv[1] for pv, _ in pair_list], np.int64)

# 관절 위치(관절 큐브 정점들의 평균)도 함께 움직이게 '가상 정점'으로 추가
vg = json.load(open(os.path.join(src, "mesh_metadata/basemesh_vertex_groups.json")))
JOINTS = ["joint-l-eye", "joint-r-eye", "joint-ground", "joint-pelvis", "joint-spine-1", "joint-spine-2", "joint-spine-3", "joint-spine-4", "joint-neck",
          "joint-head", "joint-head-2", "joint-jaw", "joint-l-clavicle", "joint-r-clavicle", "joint-l-shoulder", "joint-r-shoulder",
          "joint-l-elbow", "joint-r-elbow", "joint-l-hand", "joint-r-hand", "joint-l-upper-leg", "joint-r-upper-leg",
          "joint-l-knee", "joint-r-knee", "joint-l-ankle", "joint-r-ankle"]
def group_verts(name):
    g = vg[name]
    ids = []
    for a, b in g:  # [시작, 끝] 구간 목록
        ids.extend(range(a, b + 1))
    return ids
joint_ids = {}
for j in JOINTS:
    if j in vg:
        joint_ids[j] = group_verts(j)

Fb = F
nb = len(src_v)
body = src_v  # 본체 정점(UV 분리 후) 각각의 원본 정점 번호
J = list(joint_ids.keys())
NV = nb + len(J)

def expand(offsets_full):
    """원본 전체 정점 오프셋 → (본체 정점 + 관절 가상 정점)"""
    o = np.zeros((NV, 3), np.float32)
    o[:nb] = offsets_full[body]
    for k, j in enumerate(J):
        o[nb + k] = offsets_full[joint_ids[j]].mean(0)
    return o

def read_target(path):
    full = np.zeros((len(V), 3), np.float32)
    with gzip.open(path, "rt") as f:
        for line in f:
            p = line.split()
            if len(p) == 4:
                full[int(p[0])] = [float(p[1]), float(p[2]), float(p[3])]
    return full

base_full = V.copy()
template = expand(base_full)  # 관절 가상정점은 '위치'로 저장
template[:nb] = V[body]
uv_out = UV[src_uv]
for k, j in enumerate(J):
    template[nb + k] = V[joint_ids[j]].mean(0)

md = os.path.join(src, "targets/macrodetails")
targets = []  # (이름, 토큰 dict, 오프셋)
for g in ("male", "female"):  # 인종 평균
    acc = np.zeros((len(V), 3), np.float32)
    for r in ("african", "asian", "caucasian"):
        acc += read_target(f"{md}/{r}-{g}-young.target.gz") / 3
    targets.append((f"race-{g}", {"gender": g}, expand(acc)))
for fname in sorted(os.listdir(md)):
    if fname.startswith("universal-") and "-young-" in fname:
        _, g, _, m, w = fname.replace(".target.gz", "").split("-")
        targets.append((fname, {"gender": g, "muscle": m, "weight": w}, expand(read_target(f"{md}/{fname}"))))
for sub, key in (("height", "height"), ("proportions", "proportions")):
    for fname in sorted(os.listdir(f"{md}/{sub}")):
        if "-young-" not in fname:
            continue
        g, _, m, w, v = fname.replace(".target.gz", "").split("-")
        targets.append((f"{sub}/{fname}", {"gender": g, "muscle": m, "weight": w, key: v}, expand(read_target(f"{md}/{sub}/{fname}"))))

# 8비트 양자화 (타깃·축별 스케일)
blob = bytearray()
meta_t = []
for name, tok, off in targets:
    sc = np.maximum(np.abs(off).max(0), 1e-6) / 127.0
    q = np.clip(np.round(off / sc), -127, 127).astype(np.int8)
    meta_t.append({"name": name, "tokens": tok, "scale": [float(x) for x in sc]})
    blob += q.tobytes()

os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "anny_adult.bin"), "wb") as f:
    f.write(template.astype(np.float32).tobytes())
    f.write(Fb.astype(np.uint16).tobytes())
    f.write(uv_out.astype(np.float32).tobytes())
    f.write(bytes(blob))
json.dump({
    "source": "Anny (NAVER LABS, Apache-2.0) / MakeHuman MPFB2 assets (CC0)",
    "units": "decimeter", "uv": True, "nBody": int(nb), "nVerts": int(NV), "nTris": int(len(Fb)),
    "joints": {j: int(nb + k) for k, j in enumerate(J)},
    "targets": meta_t,
}, open(os.path.join(out, "anny_adult.json"), "w"))
print("verts", NV, "tris", len(Fb), "targets", len(targets), "bytes", os.path.getsize(os.path.join(out, "anny_adult.bin")))
