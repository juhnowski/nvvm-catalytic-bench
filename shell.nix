{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

let
  cuda = pkgs.cudaPackages_13_2;
in
pkgs.mkShell {
  nativeBuildInputs = with pkgs; [
    rustup
    pkg-config
    llvmPackages_21.llvm
    llvmPackages_21.libllvm
    llvmPackages_21.libclang
  ];

  buildInputs = [
    cuda.cudatoolkit
    pkgs.openssl
    pkgs.libxml2
    pkgs.zlib
  ];

  CUDA_PATH = "${cuda.cudatoolkit}";
  LLVM_CONFIG_21 = "${pkgs.llvmPackages_21.llvm.dev}/bin/llvm-config";
  USE_PREBUILT_LLVM = "0";
  LIBCLANG_PATH = "${pkgs.llvmPackages_21.libclang.lib}/lib";
  BINDGEN_EXTRA_CLANG_ARGS = "-isystem ${pkgs.stdenv.cc.libc.dev}/include";

  shellHook = ''
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${cuda.cudatoolkit}/nvvm/lib64:${cuda.cudatoolkit}/lib64:$LD_LIBRARY_PATH"
  '';
}
