use std::num::NonZeroUsize;
use candle_core::{Device, Result, Tensor};
use candle_transformers::models::llama::Cache;
use dashmap::DashMap;
use lru::LruCache;
use std::sync::Arc;

#[derive(Clone)]
pub struct CandleCache {
    device: Device,
    kv_store: Arc<DashMap<(usize, usize, usize), Arc<Tensor>>>, // (layer, head, pos)
    lru: Arc<LruCache<(usize, usize, usize), ()>>,
    tmax_ram_gb: usize,
}

impl CandleCache {
    pub fn new(device: &Device, tmax_ram_gb: usize) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            kv_store: Default::default(),
            lru: Arc::new(LruCache::new(NonZeroUsize::new(100_000).unwrap())), // ~256M entries
            tmax_ram_gb,
        })
    }

    pub fn get_or_compute(
        &self,
        layer: usize,
        head: usize,
        pos: usize,
        compute_fn: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        let key = (layer, head, pos);
        if let Some(kv) = self.kv_store.get(&key) {
            self.lru.promote(&key);
            return Ok(kv.value().clone().to_device(&self.device)?);
        }
        
        let kv = compute_fn()?; // Get tensor from compute function
        let kv_arc = Arc::new(kv.to_device(&Device::Cpu)?);
        self.kv_store.insert(key.clone(), kv_arc.clone());
        self.lru.put(key.clone(), ());
        Ok(kv_arc.to_device(&self.device)?)
    }
}
