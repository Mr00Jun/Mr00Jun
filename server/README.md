# FitMe 실사 머리 서버 (GPU)

앱에서 영상 스캔한 얼굴을 **3D 가우시안 스플래팅**으로 학습해, 사진처럼 실제와 같은 머리(`head.ply`)를 만들어 돌려주는 서버입니다.

```
휴대폰 앱 ──(배경 지운 머리 사진 + 카메라 자세 zip)──▶ 이 서버 (nerfstudio splatfacto, GPU 5~10분)
        ◀──────────────(head.ply, 머리만 잘라낸 3D 가우시안)──────────
```

- 카메라 자세는 앱이 얼굴 랜드마크로 이미 계산해서 보냅니다. 피부/머리카락은 특징점이 적어 COLMAP 이 자주 실패하므로, 그 단계를 건너뛰고 학습 중 자세를 미세 보정(SO3xR3)합니다.
- 학습이 끝나면 **원본 사진과 중간 결과는 자동 삭제**하고 `head.ply` 만 남깁니다. 앱이 결과를 받아가면 그것도 삭제 요청합니다.

## 필요한 것
- **NVIDIA GPU** (VRAM 12GB 이상 권장: RTX 3060 12GB / 4070 이상, 클라우드 A10G·L4·A100 등)
- Docker + NVIDIA Container Toolkit
- 앱이 HTTPS(GitHub Pages)라서 서버도 **HTTPS 주소**가 필요합니다 (RunPod 프록시 주소나 Cloudflare Tunnel 이면 자동으로 HTTPS)

## 방법 1: RunPod (가장 쉬움, 시간당 과금)
1. https://www.runpod.io 가입 → 크레딧 충전
2. **Pods → Deploy** → GPU 선택 (예: RTX 4090 / L4 / A5000)
3. **Container Image** 에 이 폴더로 빌드한 이미지 주소 입력
   (Docker Hub 등에 올려야 함: `docker build -t <내아이디>/fitme-head-server . && docker push <내아이디>/fitme-head-server`)
4. **Expose HTTP Ports**: `8000`
5. **Environment Variables**:
   - `ACCESS_KEY` = 아무 긴 비밀 문자열 (앱에 입력할 값)
   - `ALLOW_ORIGINS` = `https://mr00jun.github.io`
6. 배포 후 Connect 메뉴의 `https://<pod-id>-8000.proxy.runpod.net` 가 서버 주소입니다.
7. 앱 **내 정보 → 실사 머리** 에 서버 주소/접근 키 입력 → 동의 체크 → **연결 확인**

> 쓰지 않을 때는 Pod 를 **Stop** 해야 과금이 멈춥니다.

## 방법 2: 내 PC (NVIDIA 그래픽카드가 있을 때, 무료)
```bash
cd server
docker build -t fitme-head-server .
docker run --gpus all -p 8000:8000 \
  -e ACCESS_KEY=여기에-긴-비밀문자열 \
  -e ALLOW_ORIGINS=https://mr00jun.github.io \
  -v fitme-data:/data \
  fitme-head-server
```
휴대폰 앱에서 접속하려면 HTTPS 주소가 필요하므로 Cloudflare Tunnel 등을 씁니다:
```bash
cloudflared tunnel --url http://localhost:8000
# 출력되는 https://xxxx.trycloudflare.com 을 앱의 서버 주소에 입력
```

## 설정 (환경변수)
| 이름 | 기본값 | 설명 |
|---|---|---|
| `ACCESS_KEY` | (필수) | 앱이 보내는 `X-Access-Key` 와 같아야 요청을 받음 |
| `ALLOW_ORIGINS` | `*` | 앱 주소 (쉼표 구분) |
| `MAX_ITERS` | `7000` | 학습 반복 수. 15000~30000 이면 더 선명하지만 2~4배 오래 걸림 |
| `KEEP_INPUTS` | `0` | `1` 이면 원본 사진/중간 결과 보관 (디버깅용) |
| `FAKE_TRAIN` | `0` | `1` 이면 GPU 학습 없이 API 흐름만 시험 (초기 점구름을 그대로 반환) |

## API
| | |
|---|---|
| `GET /health` | 서버 상태 |
| `POST /jobs` (multipart `file`=zip) | 작업 등록 → `{"id"}` |
| `GET /jobs/{id}` | `{"status": queued/running/done/error, "progress", "message"}` |
| `GET /jobs/{id}/head.ply` | 결과 |
| `DELETE /jobs/{id}` | 삭제 |

`GET /health` 외에는 헤더 `X-Access-Key` 가 필요합니다.

## 검증 상태
- ✅ API·업로드·진행 확인·결과 다운로드·삭제: 앱과 연결해 `FAKE_TRAIN=1` 로 끝까지 확인
- ✅ 앱이 보내는 카메라 자세: 얼굴 랜드마크를 각 카메라로 투영해 사진 속 얼굴과 일치 확인
- ✅ nerfstudio 정규화 좌표 → 앱 좌표 역변환(`postprocess.py`): 합성 데이터로 오차 1e-7 확인
- ⚠️ **실제 GPU 학습(ns-train/ns-export)은 GPU 환경에서 아직 실행해 보지 않았습니다.**
  첫 실행 시 `train.log`(작업 폴더)와 서버 로그를 확인해 주세요. nerfstudio 버전에 따라 CLI 옵션 이름이 다를 수 있습니다.

## 파일
- `app.py` – FastAPI 서버 (작업 큐, 인증, CORS)
- `pipeline.py` – zip 풀기 → `ns-train splatfacto` → `ns-export gaussian-splat` → 후처리
- `postprocess.py` – 정규화 좌표 역변환, 턱 아래/부유물 제거
