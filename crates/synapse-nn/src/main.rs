#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use synapse_nn::codegen::write_all_artifacts;
use synapse_nn::keccak::to_hex;
use synapse_nn::trainer::train_and_quantize;

fn main() -> ExitCode {
    let artifact = train_and_quantize();
    let root = env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));

    if let Err(err) = write_all_artifacts(&root, &artifact) {
        eprintln!("Failed writing generated artifacts: {err}");
        return ExitCode::FAILURE;
    }

    let hash_hex = to_hex(&artifact.model.model_hash());
    let m = &artifact.metrics;
    println!("SynapseNN deterministic quantized MLP built successfully:");
    println!("  MODEL_HASH         : {hash_hex}");
    println!(
        "  Float test acc     : {:.2}% ({}/{})",
        m.float_test_accuracy * 100.0,
        (m.float_test_accuracy * m.test_samples as f64).round() as usize,
        m.test_samples
    );
    println!(
        "  Quantized test acc : {:.2}%",
        m.quantized_test_accuracy * 100.0
    );
    println!(
        "  Per-class acc      : Calm={:.2}% | Volatile={:.2}% | ToxicMEV={:.2}%",
        m.per_class_accuracy[0] * 100.0,
        m.per_class_accuracy[1] * 100.0,
        m.per_class_accuracy[2] * 100.0,
    );
    ExitCode::SUCCESS
}
