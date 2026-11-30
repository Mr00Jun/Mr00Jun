# FitMe 아바타 (MVP)

사진과 신체 정보로 나만의 3D 아바타를 만들고, 옷 사진을 찍어 옷장에 등록하는 모바일 웹앱(PWA)입니다.

## 기능
1. **신체 정보 입력** – 성별, 키, 몸무게(BMI 자동 계산), 체형(마른형/보통/근육형/글래머형/통통형)
2. **영상 얼굴 스캔 (추천)** – Face ID 처럼 고개를 천천히 좌우로 돌리면 각도별(−50°~+50°) 최적 프레임을 자동 수집
   - **다시점 3D 복원**: 여러 각도에서 같은 얼굴 점 468개를 추적해 약원근 카메라 + 강체 모델로 번갈아 최소제곱 → 실제 깊이(코 높이·턱선)를 측정 (`src/lib/reconstruct.ts`)
   - **다각도 텍스처**: 얼굴은 표준 UV 펼침에 각 부위를 가장 정면으로 본 프레임 위주로 합성, 머리 옆면은 옆 프레임에서 가져옴
   - 프레임별 얼굴 깊이 버퍼로 가려진 부분(코 뒤 볼, 얼굴 뒤 머리) 제외, MediaPipe Selfie Segmenter 로 배경 제외
   - **실사 머리 (내 GPU 서버)**: 서버를 연결하면 5° 간격으로 촘촘히 스캔해 서버에서 3D 가우시안 스플래팅으로 학습 → 사진 같은 머리를 아바타에 부착 (Spark 렌더러). 설치는 [`server/README.md`](server/README.md)
3. **사진 얼굴 촬영 (대안: 정면 · 옆 · 뒤)** – 타원 가이드에 맞춰 촬영
   - 정면 사진에서 **MediaPipe Face Landmarker**로 얼굴 3D 랜드마크 478개를 추출 → **실제 얼굴 형상 메시**(코 높이, 광대, 턱선, 눈/입 위치)를 만들고 사진을 그대로 입힘
   - 얼굴 폭·길이에 맞춘 두개골을 얼굴 뒤에 밀착시키고, 이마·머리카락은 같은 투영으로 이어 붙임. 옆/뒤 사진은 옆머리·뒷머리 텍스처로 사용
   - 랜드마크 위치(양 볼·이마)에서 **피부톤 자동 추출**, 이마 위에서 머리카락 색 추정
   - 분석은 모두 브라우저 안에서 실행 (모델 파일은 `public/mediapipe/` 에 포함, 외부 CDN 불필요)
   - 타이머(3초/10초), 전·후면 카메라 전환, 앨범 업로드, 좌우 반전 지원
3. **전신 촬영 (선택)** – 있으면 피부톤 추출에 함께 사용
4. **3D 아바타** – 키/몸무게/체형으로 몸을 파라메트릭하게 생성, **속옷만 입은 상태**로 표시
   - 드래그 회전 / 핀치 확대, 피부톤·속옷 색 직접 변경 가능
5. **옷장** – 옷 사진 촬영 → 단색 배경 자동 제거(강도 조절) → 이름·종류 지정해 저장

모든 데이터는 기기 안(IndexedDB)에만 저장되고 서버로 전송되지 않습니다.

## 실행
```bash
npm install
npm run dev      # http://localhost:5173 (같은 와이파이의 폰에서는 표시되는 Network 주소로 접속)
npm run build    # dist/ 에 정적 파일 생성
```
> 휴대폰 카메라는 **HTTPS** 에서만 켜집니다. 폰에서 테스트할 땐 배포(Vercel/Netlify 등)하거나
> HTTPS 터널을 쓰세요. 카메라를 못 쓰면 자동으로 앨범 업로드로 대체됩니다.

## 자동 배포 (GitHub Pages)
`main` 브랜치에 올라오면 `.github/workflows/deploy.yml` 이 빌드해서
**https://mr00jun.github.io/Mr00Jun/** 에 배포합니다. (HTTPS 라서 휴대폰 카메라도 바로 동작)

처음 한 번만 설정:
1. 저장소 **Settings → Pages → Build and deployment → Source** 를 **GitHub Actions** 로 선택
2. **Settings → General → Default branch** 를 `main` 으로 변경 (선택)

이후에는 `main` 에 합칠 때마다 자동 배포되고, **Actions** 탭에서 진행 상황을 볼 수 있습니다.

## 구조
```
src/
  App.tsx                  온보딩(3단계) + 탭(아바타/옷장/내 정보)
  avatar/buildAvatar.ts    키·몸무게·체형 → three.js 인체 메시 + 속옷
  components/Avatar3D.tsx  3D 뷰어 (OrbitControls, 조명, 그림자, 얼굴 텍스처)
  components/CameraCapture.tsx  카메라 촬영 모달 (가이드, 타이머, 업로드)
  components/PhotoSlots.tsx     정면/옆/뒤 사진 슬롯
  components/Closet.tsx    옷장 (등록, 배경 제거, 분류)
  avatar/buildHead.ts      랜드마크 → 얼굴 메시 + 두개골 맞춤 + 텍스처 굽기
  avatar/faceTopology.ts   MediaPipe 표준 얼굴 메시 삼각형 (Apache-2.0)
  lib/faceMesh.ts          MediaPipe Face Landmarker 실행
  lib/image.ts             크롭, 피부톤 추출, 배경 제거, 머리 텍스처 합성
  lib/db.ts                IndexedDB 저장
```

## 현재 한계와 다음 단계
- 얼굴 깊이는 정면 사진 한 장으로 추정하므로 옆모습(코 높이·턱 돌출)은 실제와 약간 다를 수 있습니다.
  → 옆 사진 실루엣으로 깊이 보정, 또는 서버 3D 얼굴 복원 모델(DECA/EMOCA, FLAME) 연동
- 귀와 뒷머리 모양은 사진 텍스처일 뿐 형상은 타원체입니다.
- 몸은 입력값 기반 근사 모델입니다. → 전신 사진에서 실루엣/포즈 추정(SMPL 계열)으로 치수 보정
- 옷 배경 제거는 단색 배경 기준 → 세그멘테이션 모델로 교체 가능
- 옷 입히기(가상 피팅)는 다음 단계
