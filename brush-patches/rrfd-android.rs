// FitMe 패치: Brush 의 안드로이드 파일 선택(rrfd)을 jni 0.22 API 에 맞게 수정
// (원본은 jni 0.21 API 라서 Brush main 에서 안드로이드 빌드가 깨져 있음)
use jni::objects::{Global, JClass};
use jni::sys::jint;
use jni::{EnvUnowned, JavaVM, jni_sig, jni_str};
use lazy_static::lazy_static;
use std::os::fd::FromRawFd;
use std::sync::Arc;
use std::sync::RwLock;
use tokio::fs::File;
use tokio::sync::mpsc::Sender;

lazy_static! {
    static ref VM: RwLock<Option<Arc<JavaVM>>> = RwLock::new(None);
    static ref CHANNEL: RwLock<Option<Sender<Option<File>>>> = RwLock::new(None);
    static ref FILE_PICKER_CLASS: RwLock<Option<Global<JClass<'static>>>> = RwLock::new(None);
}

#[allow(unused)]
pub fn jni_initialize(vm: Arc<JavaVM>) {
    // JNI_OnLoad 에서 호출되므로 앱 클래스를 찾을 수 있음. 이후 다른 스레드에서 쓰도록 전역 참조로 보관.
    let class = vm
        .attach_current_thread(|env| -> jni::errors::Result<Global<JClass<'static>>> {
            let class = env.find_class(jni_str!("com/splats/app/FilePicker"))?;
            env.new_global_ref(class)
        })
        .expect("Failed to find FilePicker class");
    *FILE_PICKER_CLASS.write().expect("Failed to write JNI data.") = Some(class);
    *VM.write().expect("Failed to write JNI data.") = Some(vm);
}

#[allow(unused)]
pub(crate) async fn pick_file() -> std::io::Result<File> {
    let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
    {
        let mut channel = CHANNEL
            .write()
            .map_err(|_| std::io::Error::other("Failed to initialize file picker channel"))?;
        *channel = Some(sender);
    }

    // 잠금/참조를 모두 놓은 뒤에 결과를 기다리도록 범위를 나눔
    {
        let java_vm = VM.read().unwrap().clone().expect("Failed to initialize Java VM");
        java_vm
            .attach_current_thread(|env| -> jni::errors::Result<()> {
                let guard = FILE_PICKER_CLASS.read().expect("Failed to read FilePicker class");
                let class = guard.as_ref().expect("Failed to get class reference");
                env.call_static_method(class, jni_str!("startFilePicker"), jni_sig!("()V"), &[])?;
                Ok(())
            })
            .map_err(|e| std::io::Error::other(format!("JNI error: {e:?}")))?;
    }

    match receiver.recv().await {
        Some(Some(file)) => Ok(file),
        Some(None) => Err(std::io::Error::new(std::io::ErrorKind::NotFound, "No file selected")),
        None => Err(std::io::Error::other("Failed to receive file picker result")),
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_com_splats_app_FilePicker_onFilePickerResult<'local>(
    _env: EnvUnowned<'local>,
    _class: JClass<'local>,
    fd: jint,
) {
    let file = if fd < 0 {
        None
    } else {
        // SAFETY: Java 쪽에서 열린 파일 디스크립터를 넘겨줌
        Some(unsafe { tokio::fs::File::from_raw_fd(fd) })
    };
    if let Ok(ch) = CHANNEL.read()
        && let Some(ch) = ch.as_ref()
    {
        let _ = ch.try_send(file);
    }
}
