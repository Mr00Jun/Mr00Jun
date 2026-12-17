"""앱이 바로 불러오는 'FitMe 아바타 파일'(.zip) 만들기 — 360° 실사(realAvatar)만 담음.
앱: 설정 → 내 아바타 파일 → 📥 불러오기 (기존 얼굴·체형 정보는 그대로 두고 360° 실사만 추가)."""
import json
import time
import zipfile


def avatar_zip(ply_path, meta, out_zip):
    now = int(time.time() * 1000)
    data = {'realAvatar': {'ply': {'__bin': 0, 't': 'ArrayBuffer'}, 'heightM': meta['heightM'], 'headY': meta['headY'], 'createdAt': now}}
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr('avatar.json', json.dumps({'magic': 'fitme-avatar', 'v': 1, 'createdAt': now, 'data': data}))
        z.write(ply_path, 'bin/0')
    return out_zip
