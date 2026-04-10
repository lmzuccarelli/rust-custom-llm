.PHONY: all clean-all build build-debug build-cross create-configs deploy start-service restart-service stop-service

all: clean-all build

build-debug: 
	cargo build

build: 
	cargo build --release

verify:
	cargo clippy --all-targets --all-features

fmt:
	rustfmt --check src/*.rs --edition 2024

clean-all:
	rm -rf cargo-test*
	cargo clean
	rm -rf ./target/release


