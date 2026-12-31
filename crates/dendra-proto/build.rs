//! Generates the messages, the client and the server from the proto file.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    grpc_compio_build::compile_protos("proto/thinker.proto")?;
    Ok(())
}
