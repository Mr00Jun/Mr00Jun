"""사람 영역 마스크: rembg(isnet, 머리카락 경계가 깔끔) + MediaPipe 사람 분할(뒷모습·목도 안정적).
isnet 은 바닥의 물건을 같이 잡을 때가 있어 MediaPipe 가 사람이라고 한 곳 근처에서만 믿음."""
import glob
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

MP_MODEL = Path(__file__).resolve().parents[2] / 'public' / 'mediapipe' / 'selfie_multiclass_256x256.tflite'


def make(img_dir, out_dir, log=print):
    from rembg import new_session, remove
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    os.makedirs(out_dir, exist_ok=True)
    todo = [f for f in sorted(glob.glob(img_dir + '/*.jpg'))
            if not os.path.exists(os.path.join(out_dir, os.path.basename(f)[:-4] + '.png'))]
    if not todo:
        return
    sess = new_session('isnet-general-use')
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(MP_MODEL)), output_category_mask=False, output_confidence_masks=True))
    for k, f in enumerate(todo):
        im = Image.open(f).convert('RGB')
        a = np.asarray(im)
        iso = np.asarray(remove(im, session=sess, only_mask=True), np.float32) / 255
        r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(a)))
        conf = np.stack([np.squeeze(m.numpy_view()) for m in r.confidence_masks], -1)
        person = conf[..., 1:5].sum(-1)  # 머리카락·몸 피부·얼굴 피부·옷
        near = ndimage.binary_dilation(person > 0.3, iterations=max(4, a.shape[0] // 120))
        m = np.maximum(iso * near, np.clip((person - 0.5) * 4, 0, 1))
        lab, n = ndimage.label(m > 0.5)  # 가장 큰 덩어리(본인)만
        if n > 1:
            sizes = ndimage.sum(np.ones_like(m), lab, range(1, n + 1))
            keep = ndimage.binary_dilation(lab == (1 + int(np.argmax(sizes))), iterations=4)
            m = m * keep
        Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).save(os.path.join(out_dir, os.path.basename(f)[:-4] + '.png'))
        if k % 20 == 0:
            log(f'  마스크 {k + 1}/{len(todo)}')
