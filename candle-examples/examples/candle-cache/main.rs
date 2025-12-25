// examples/kv_offload.rs
use candle_transformers::models::llama::{Model as Llama, Config};
use candle_core::{Device, Tensor};

fn main() -> Result<()> {
    let device = Device::cuda_if_available(0)?;
    let vb = unsafe { candle_core::VarBuilder::from_gguf("llama-7b.gguf", &device)? };
    let config: Config = vb.get()?;
    let mut model = Llama::load(&vb, &config)?;
    let cache = CandleCache::new(&device, 32)?;

    // Hook attention forward
    let prompt = Tensor::new(&[1u32, 2, 3], &device)?.unsqueeze(0)?;
    let mut states = model.forward(&prompt, &cache, 0)?; // cache injected here
    
    // Generation loop reuses cache
    for _ in 0..100 {
        let logits = model.forward(&next_token, &cache, prompt_len + 1)?;
        // Sample, append to prompt, cache hit on existing KV
    }
    Ok(())
}
