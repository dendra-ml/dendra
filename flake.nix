{
  description = "Dendra development shells";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "aarch64-linux" "x86_64-linux" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [ rustc cargo clippy rustfmt rust-analyzer protobuf pkg-config ];
          LD_LIBRARY_PATH = pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux
            (pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ]);
        };
        # Reference outputs from Hugging Face transformers.
        reference = pkgs.mkShell {
          packages = [ (pkgs.python3.withPackages (p: [ p.torch p.transformers p.safetensors ])) ];
        };
      });
    };
}
