"""FitMe 패치: brush-js(웹 학습)를 앱 안에서 쓰기 위한 최소 추가
 1) startTrainingFromUrl(url, config_fn): 메모리의 zip(blob: URL)으로 학습 시작 (휴대폰엔 폴더 선택기가 없음)
 2) Training.exportPly(): 현재 학습 결과를 .ply 바이트로 내보내기
 3) brush-vfs: blob: URL 을 https:// 로 바꾸지 않도록
"""
import re, sys
root = sys.argv[1]

p = f"{root}/crates/brush-vfs/src/data_source.rs"
s = open(p).read()
s = s.replace('if url.starts_with("https://") || url.starts_with("http://") {',
              'if url.starts_with("https://") || url.starts_with("http://") || url.starts_with("blob:") {', 1)
assert 'starts_with("blob:")' in s
open(p, "w").write(s)

p = f"{root}/apps/brush-js/Cargo.toml"
s = open(p).read()
s = s.replace('brush-render.path = "../../crates/brush-render"',
              'brush-render.path = "../../crates/brush-render"\nbrush-serde.path = "../../crates/brush-serde"', 1)
open(p, "w").write(s)

p = f"{root}/apps/brush-js/src/lib.rs"
s = open(p).read()
start_url = '''
    /// FitMe: 메모리 zip(blob: URL) 등 URL 데이터셋으로 학습 시작
    #[wasm_bindgen(js_name = startTrainingFromUrl)]
    pub fn start_training_from_url(&self, url: String, config_fn: js_sys::Function) -> Training {
        let source = DataSource::Url(url);
        let device = self.device_override.clone().unwrap_or_else(default_device);
        let process = create_process_with_device(source, device, async move |init| {
            bridge_config_callback(config_fn, init).await
        });
        Training {
            stream: Mutex::new(process.stream),
            splat_view: process.splat_view,
        }
    }
'''
anchor = '    /// Start training from a directory picked via `window.showDirectoryPicker()`.'
assert anchor in s
s = s.replace(anchor, start_url + "\n" + anchor, 1)
export = '''
    /// FitMe: 현재 학습된 가우시안을 .ply 바이트로
    #[wasm_bindgen(js_name = exportPly)]
    pub async fn export_ply(&self) -> Result<js_sys::Uint8Array, JsValue> {
        let splats = self.splat_view.latest().ok_or_else(|| js_err_str("아직 학습 결과가 없어요"))?;
        let bytes = brush_serde::splat_to_ply(splats.clone(), None)
            .await
            .map_err(|e| js_err_str(&format!("{e:#}")))?;
        Ok(js_sys::Uint8Array::from(bytes.as_slice()))
    }
'''
anchor2 = '    /// Snapshot the current splats. Returns `null` if no splats have been'
assert anchor2 in s
s = s.replace(anchor2, export + "\n" + anchor2, 1)
open(p, "w").write(s)
print("patched")
