use std::os::raw::c_void;
use std::sync::Arc;

use crate::ui::app::App;

#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn JNI_OnLoad(vm: *mut jni::sys::JavaVM, _: *mut c_void) -> jni::sys::jint {
    // FitMe 패치(jni 0.22): 원시 포인터로 받아 안전하게 감쌈
    let vm_ref = Arc::new(unsafe { jni::JavaVM::from_raw(vm) });
    rrfd::android::jni_initialize(vm_ref);
    jni::sys::JNI_VERSION_1_6
}

#[unsafe(no_mangle)]
fn android_main(app: winit::platform::android::activity::AndroidApp) {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            android_logger::init_once(
                android_logger::Config::default().with_max_level(log::LevelFilter::Info),
            );
            brush_process::burn_init_setup().await;

            eframe::run_native(
                "Brush",
                eframe::NativeOptions {
                    // Build app display.
                    viewport: egui::ViewportBuilder::default(),
                    android_app: Some(app),
                    ..Default::default()
                },
                Box::new(|cc| Ok(Box::new(App::new(cc, None)))),
            )
            .unwrap();
        });
}
