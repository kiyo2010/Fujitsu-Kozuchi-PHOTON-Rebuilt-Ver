"""Build the Shino Engine worker with a compatible llama.cpp checkout."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    layout=parser.add_mutually_exclusive_group()
    layout.add_argument("--llama-source",type=Path,help="llama.cpp checkout directory")
    layout.add_argument("--engine",type=Path,help="ShinoEngine directory")
    parser.add_argument("--llama-lib",type=Path,help="Directory containing the llama.cpp shared libraries")
    parser.add_argument("--cuda-lib",type=Path,help="Optional CUDA library directory")
    gpu=parser.add_mutually_exclusive_group()
    gpu.add_argument("--vulkan",action="store_true",help="Windows: build the worker with llama.cpp's Vulkan backend")
    gpu.add_argument("--cuda",action="store_true",help="Windows: build the worker with llama.cpp's CUDA backend (CUDA Toolkit required)")
    gpu.add_argument("--metal",action="store_true",help="Apple Silicon: build with llama.cpp Metal offload")
    native_name="photon-core.exe" if os.name=="nt" else "photon-core"
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--portable", action="store_true",
                        help="omit host-only optimizations")
    tuning.add_argument("--native-tuning", action="store_true",
                        help="enable host-specific build optimizations only on this machine")
    parser.add_argument("--ipo", action="store_true", help="enable CMake release IPO where supported")
    parser.add_argument("--reuse-build",action="store_true",
                        help="verify and reuse the Linux portable CPU worker by content fingerprint")
    parser.add_argument("--force",action="store_true",help="rebuild even when --reuse-build would hit")
    parser.add_argument("-j","--jobs",type=int,help="cap CMake parallel compiler jobs")
    parser.add_argument("--output",type=Path,default=ROOT/".build"/native_name)
    args=parser.parse_args()
    if args.force and not args.reuse_build:
        parser.error("--force only applies with --reuse-build")
    if args.jobs is not None and (args.jobs < 1 or (os.name != "nt" and sys.platform != "darwin")):
        parser.error("--jobs requires CMake on Windows or macOS and a positive limit")
    if args.reuse_build and (not sys.platform.startswith("linux") or args.native_tuning):
        parser.error("--reuse-build is restricted to portable Linux CPU builds")
    if args.metal and (sys.platform!="darwin" or platform.machine().lower()!="arm64"):
        parser.error("--metal requires Apple Silicon macOS")
    if args.vulkan and os.name!="nt":
        parser.error("--vulkan is for the Windows build; elsewhere build llama.cpp with GGML_VULKAN=ON")
    if args.cuda and os.name!="nt":
        parser.error("--cuda is for the Windows build; on Linux follow CUDA.md and pass --cuda-lib")
    if args.llama_source is not None:
        headers=args.llama_source.resolve()
        library=args.llama_lib or headers/"build/bin"
        cuda=args.cuda_lib
    else:
        engine=(args.engine or Path.home()/"ShinoEngine").resolve()
        headers=engine/"src/llama.cpp"
        library=args.llama_lib or engine/"bin-unlock-parallel"
        cuda=args.cuda_lib or engine/"cuda/lib"
    library=library.resolve()
    cuda=cuda.resolve() if cuda is not None else None
    binary=args.output.resolve()
    binary.parent.mkdir(parents=True,exist_ok=True)
    if os.name=="nt" or sys.platform=="darwin":
        if args.llama_lib is not None or args.cuda_lib is not None:
            parser.error("the Windows and macOS builds use the llama.cpp source via CMake")
        if os.name=="nt":
            if binary.suffix.lower()!=".exe":
                parser.error("Windows output must be an .exe file")
            # Build for the machine Python runs on: x64, or ARM64 (where MSVC's ggml-cpu needs GGML_NATIVE).
            arm64=platform.machine().upper() in ("ARM64","AARCH64")
            build_dir=ROOT/".build"/("vk" if args.vulkan else "cuda" if args.cuda else "windows")
            # Vulkan's shader generator builds in a nested CMake project whose deepest paths are
            # about 180 characters below the build directory, and MSBuild stops at 260.
            if args.vulkan and len(str(build_dir))>80:
                parser.error(f"move the checkout to a shorter path: {build_dir} is too long for the Vulkan build")
            platform_options=["-A","ARM64" if arm64 else "x64",
                              f"-DGGML_VULKAN={'ON' if args.vulkan else 'OFF'}",f"-DGGML_CUDA={'ON' if args.cuda else 'OFF'}",
                              f"-DGGML_NATIVE={'ON' if (args.native_tuning or arm64) and not args.portable else 'OFF'}"]
            worker_name=binary.stem
        else:
            build_dir=ROOT/".build"/("macos-metal" if args.metal else "macos")
            platform_options=[f"-DGGML_METAL={'ON' if args.metal else 'OFF'}","-DGGML_BLAS=OFF","-DGGML_CUDA=OFF",
                              f"-DGGML_NATIVE={'ON' if args.native_tuning else 'OFF'}"]
            worker_name=binary.name
        subprocess.run([
            "cmake","-S",str(ROOT),"-B",str(build_dir),*platform_options,
            "-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=OFF",
            f"-DSHINO_IPO={'ON' if args.ipo else 'OFF'}",
            f"-DSHINO_LLAMA_SOURCE={headers}",f"-DSHINO_WORKER_DIR={binary.parent}",
            f"-DSHINO_WORKER_NAME={worker_name}",
        ],check=True)
        subprocess.run(["cmake","--build",str(build_dir),"--config","Release",
                        "--target","photon-core","--parallel",
                        *([str(args.jobs)] if args.jobs is not None else [])],check=True)
        return
    if not (headers/"include/llama.h").is_file() or not (library/"libllama.so").is_file():
        parser.error("specify the matching llama.cpp checkout and shared build with --llama-source and --llama-lib")
    search_paths=[library]
    cuda_runtime=[]
    if cuda is not None and all((cuda/f"lib{name}.so").exists() for name in ("cudart","cublas","cublasLt")):
        search_paths.append(cuda)
        cuda_runtime=["-Wl,--no-as-needed","-L",str(cuda),"-lcudart","-lcublas","-lcublasLt","-Wl,--as-needed"]
    search_path=":".join(map(str,search_paths))
    if args.ipo:
        parser.error("--ipo requires the CMake source build")
    local_flags = []
    if args.native_tuning:
        local_flags.append("-mcpu=native" if platform.machine().lower() in {"arm64", "aarch64"} else "-march=native")
    preprocessor = ["-std=c++17","-O3",*local_flags,"-I",str(headers/"include"),
                    "-I",str(headers/"ggml/include"),"-I",str(headers/"vendor"),
                    str(ROOT/"src/convert_unlock.cpp")]
    command = ["g++",*preprocessor,"-L",str(library),
               "-Wl,--disable-new-dtags",f"-Wl,-rpath,{search_path}",f"-Wl,-rpath-link,{search_path}",
               "-lllama","-lggml","-lggml-base",*cuda_runtime,"-o",str(binary)]
    if args.reuse_build:
        if cuda_runtime or any(library.glob("libggml-cuda.so*")) or any(library.glob("libggml-vulkan.so*")):
            parser.error("--reuse-build does not accept CUDA or Vulkan libraries")
        from photon_build_cache import build_cached
        try:
            rebuilt = build_cached(command,preprocessor,library,binary,force=args.force)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            parser.error(f"could not verify portable build inputs: {error}")
        print("Compiled worker." if rebuilt else "Verified cached worker.")
    else:
        subprocess.run(command,check=True)


if __name__=="__main__":
    main()
