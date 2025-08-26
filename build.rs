use burn_import::burn::graph::RecordType;
use burn_import::onnx::ModelGen;

fn main() {
    ModelGen::new()
        .input("src/model/sine-big-layers.onnx")
        .out_dir("model/")
        .record_type(RecordType::Bincode)
        .embed_states(true)
        .run_from_script();
}
