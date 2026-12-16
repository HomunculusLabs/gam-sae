//! Lets the extension find the CUDA libraries of pip-installed `nvidia-*` wheels.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    for library in ["cuda_runtime", "cuda_nvrtc", "nvjitlink", "cublas", "cusparse", "cusolver"] {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-rpath,$ORIGIN/../nvidia/{library}/lib");
    }
}
