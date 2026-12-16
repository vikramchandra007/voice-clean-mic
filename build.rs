// Embeds the Windows application icon and version metadata into Voice.exe.

fn main() {
    println!("cargo:rerun-if-changed=assets/voice.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/voice.ico")
            .set("ProductName", "Voice")
            .set(
                "FileDescription",
                "Voice - 100% Pure-Rust Clean Mic & Live Translation",
            )
            .set("LegalCopyright", "Voice: MIT. DeepFilterNet: MIT/Apache-2.0");
        if let Err(e) = res.compile() {
            // Never fail the build over an icon.
            println!("cargo:warning=could not embed icon/version info: {e}");
        }
    }
}
