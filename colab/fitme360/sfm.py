"""모든 프레임의 카메라 위치 계산 (COLMAP / pycolmap). 사람은 가만히 서 있고 찍는 사람이 한 바퀴 도는 영상이면
방 전체가 고정된 장면이라 앞·옆·뒤 모든 프레임이 한 좌표계로 정확히 맞춰짐."""
import json
import os
import shutil
from pathlib import Path


def run(root, log=print):
    """root/images/*.jpg → root/sparse/best (가장 많이 맞춰진 모델). 이미 있으면 건너뜀."""
    import pycolmap
    root = Path(root)
    best = root / 'sparse' / 'best'
    if (best / 'images.bin').exists():
        return best
    stats = root / 'sfm_stats.json'
    img = root / 'images'
    names = sorted(p.name for p in img.glob('*.jpg'))
    db = root / 'database.db'
    if db.exists():
        db.unlink()
    out = root / 'sparse'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = 'SIMPLE_RADIAL'
    eo = pycolmap.FeatureExtractionOptions()
    eo.max_image_size = 1600
    eo.sift.max_num_features = 8192
    eo.num_threads = os.cpu_count() or 2
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, extraction_options=eo)
    log('  특징점 추출 완료')
    # 한 바퀴 도는 영상: 앞뒤로 가까운 프레임끼리 (처음과 끝도 이어지게 원형으로) 짝을 지어 비교
    n = len(names)
    k = max(12, n // 4)
    pairs = set()
    for i in range(n):
        for d in range(1, k + 1):
            j = (i + d) % n
            if i != j:
                pairs.add((min(i, j), max(i, j)))
    pl = root / 'pairs.txt'
    pl.write_text('\n'.join(f'{names[i]} {names[j]}' for i, j in sorted(pairs)) + '\n')
    po = pycolmap.ImportedPairingOptions()
    po.match_list_path = str(pl)
    pycolmap.match_image_pairs(db, pairing_options=po)
    log(f'  프레임 짝 비교 완료 ({len(pairs)}쌍)')

    def mapping():
        opts = pycolmap.IncrementalPipelineOptions()
        opts.mapper.abs_pose_min_num_inliers = 15
        opts.mapper.abs_pose_min_inlier_ratio = 0.15
        opts.min_num_matches = 10
        for d in out.iterdir():
            shutil.rmtree(d)
        maps = pycolmap.incremental_mapping(db, img, out, opts)
        if not maps:
            return None, 0
        kbest = max(maps, key=lambda kk: maps[kk].num_reg_images())
        return kbest, maps[kbest].num_reg_images()

    kbest, nreg = mapping()
    if nreg < 0.85 * n and n <= 150:  # 덜 이어졌으면 모든 쌍을 비교해서 다시 (사진이 많으면 너무 느려서 생략)
        log(f'  {nreg}/{n} 장만 이어짐 → 전체 비교로 다시 시도')
        pycolmap.match_exhaustive(db)
        kbest, nreg = mapping()
    if kbest is None:
        raise RuntimeError('카메라 위치를 계산하지 못했어요. 배경이 보이게, 천천히 한 바퀴 돌며 다시 찍어 주세요.')
    shutil.copytree(out / str(kbest), best)
    stats.write_text(json.dumps({'reg': int(nreg), 'n': n}))
    log(f'  카메라 위치: {nreg}/{n} 장 맞춤')
    return best


def coverage(root):
    """(맞춰진 장수, 전체 장수) — run() 결과"""
    p = Path(root) / 'sfm_stats.json'
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d['reg'], d['n']
