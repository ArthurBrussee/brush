use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use brush_async::Actor;
use burn::tensor::TensorData;
use rand::{SeedableRng, seq::SliceRandom};
use tokio::sync::{Mutex, mpsc};

use crate::{
    config::LoadDatasetConfig,
    scene::{Scene, SceneBatch, view_to_packed_data},
};

/// Shared cache of GPU-ready scene batches. Each slot holds at most one
/// batch; once the running total passes `budget_bytes`, new batches bypass
/// the cache and just get re-decoded + re-packed on every visit.
///
/// Caching the packed batch (instead of the decoded `DynamicImage`) skips
/// the per-hit decode → premultiply → repack work. Cached buffers are put
/// behind a refcount first (see `share_packed`), so a hit doesn't copy the
/// pixels either: it hands out a view of the same allocation.
struct BatchCache {
    slots: Vec<Option<Arc<SceneBatch>>>,
    used_bytes: u64,
    budget_bytes: u64,
}

impl BatchCache {
    fn new(n_views: usize, budget_bytes: u64) -> Self {
        Self {
            slots: vec![None; n_views],
            used_bytes: 0,
            budget_bytes,
        }
    }

    fn get(&self, index: usize) -> Option<Arc<SceneBatch>> {
        self.slots[index].clone()
    }

    /// Whether `insert` would take this batch: nothing cached for the view
    /// yet, and it still fits the budget. Checked before caching so the
    /// packed bytes only get shared when they're actually going to be kept.
    ///
    /// Tracks exact bytes: rounding to whole MB let sub-MB images slip in
    /// for free and bypass the budget entirely.
    fn admits(&self, index: usize, batch: &SceneBatch) -> bool {
        self.slots[index].is_none() && self.used_bytes + batch.packed_bytes() < self.budget_bytes
    }

    fn insert(&mut self, index: usize, batch: Arc<SceneBatch>) {
        if !self.admits(index, &batch) {
            return;
        }
        self.used_bytes += batch.packed_bytes();
        self.slots[index] = Some(batch);
    }
}

/// Epoch-shuffled view order shared by all loader tasks, so every view is
/// drawn once before any repeats. Shuffling per task instead would interleave
/// many independent epochs, which is close to sampling with replacement.
///
/// The order depends only on `(seed, epoch)`: each task derives it locally and
/// the shared counter hands out every position exactly once.
struct ViewOrder {
    next: Arc<AtomicUsize>,
    seed: u64,
    epoch: Option<usize>,
    order: Vec<usize>,
}

impl ViewOrder {
    fn new(next: Arc<AtomicUsize>, n_views: usize, seed: u64) -> Self {
        assert!(n_views > 0, "Need at least one view in dataset");
        Self {
            next,
            seed,
            epoch: None,
            order: (0..n_views).collect(),
        }
    }

    fn next_view(&mut self) -> usize {
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        let (epoch, pos) = (n / self.order.len(), n % self.order.len());
        if self.epoch != Some(epoch) {
            let mut rng = rand::rngs::StdRng::seed_from_u64(self.seed.wrapping_add(epoch as u64));
            // Start from the identity: tasks can skip epochs, so the result
            // can't depend on the previous order.
            self.order = (0..self.order.len()).collect();
            self.order.shuffle(&mut rng);
            self.epoch = Some(epoch);
        }
        self.order[pos]
    }
}

pub struct SceneLoader {
    rx: mpsc::Receiver<SceneBatch>,
    // Owns the loader actor threads. Dropping cancels them; their
    // senders then drop, the channel closes, and `next_batch` returns.
    _actors: Vec<Actor>,
}

impl SceneLoader {
    pub fn new(scene: &Scene, seed: u64, config: &LoadDatasetConfig) -> Self {
        // Prefetch buffer: at most 4 batches ahead of the trainer.
        // Two tasks per actor share this buffer so one task's I/O can
        // overlap with the other's decode + GPU upload.
        let (tx, rx) = mpsc::channel(4);

        // Fan out only as many loaders as we have real parallelism.
        // Wasm shares one JS event loop, so extra actors just add
        // contention without overlapping I/O.
        let n_actors = if cfg!(target_family = "wasm") {
            1
        } else {
            std::thread::available_parallelism().map_or(8, |p| p.get())
        };
        const TASKS_PER_ACTOR: usize = 2;

        let views = scene.views.clone();
        let cache = Arc::new(Mutex::new(BatchCache::new(
            views.len(),
            config.max_scene_batch_cache_size,
        )));

        let next = Arc::new(AtomicUsize::new(0));
        let actors: Vec<Actor> = (0..n_actors)
            .map(|i| {
                let actor = Actor::new(&format!("dataloader-{i}"));
                for _ in 0..TASKS_PER_ACTOR {
                    let views = views.clone();
                    let cache = cache.clone();
                    let tx = tx.clone();
                    let order = ViewOrder::new(next.clone(), views.len(), seed);
                    actor
                        .run(move || run_loader(views, cache, tx, order))
                        .detach();
                }
                actor
            })
            .collect();

        Self {
            rx,
            _actors: actors,
        }
    }

    pub async fn next_batch(&mut self) -> SceneBatch {
        self.rx
            .recv()
            .await
            .expect("Scene loader channel closed unexpectedly")
    }
}

async fn run_loader(
    views: Arc<Vec<crate::scene::SceneView>>,
    cache: Arc<Mutex<BatchCache>>,
    tx: mpsc::Sender<SceneBatch>,
    mut order: ViewOrder,
) {
    loop {
        let index = order.next_view();
        let view = &views[index];

        let cached = cache.lock().await.get(index);

        let batch = if let Some(batch) = cached {
            // The cached buffer is refcounted, so this is a pointer bump
            // rather than a copy of the whole image.
            batch.as_ref().clone()
        } else {
            let raw = view
                .image
                .load()
                .await
                .expect("Scene loader failed to load an image");
            let (img_packed, has_alpha) = view_to_packed_data(raw, view.image.alpha_mode());
            let mut batch = SceneBatch {
                img_packed,
                has_alpha,
                alpha_mode: view.image.alpha_mode(),
                camera: view.camera,
            };

            let mut cache = cache.lock().await;
            if cache.admits(index, &batch) {
                // Share the pixels before caching: this hand-off and every
                // later hit then costs a refcount instead of a full copy.
                batch.img_packed = share_packed(batch.img_packed);
                cache.insert(index, Arc::new(batch.clone()));
            }
            batch
        };

        if tx.send(batch).await.is_err() {
            break;
        }
        brush_async::yield_now().await;
    }
}

/// Move the packed pixels behind a refcount, so cloning the batch out of the
/// cache doesn't copy them. Uploading to the GPU is unaffected: that copies
/// into a staging buffer either way.
fn share_packed(data: TensorData) -> TensorData {
    let (bytes, shape, dtype) = data.into_parts();
    TensorData::from_bytes(bytes.into_shared(), shape, dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_share_one_epoch_order() {
        const VIEWS: usize = 7;
        let next = Arc::new(AtomicUsize::new(0));
        let mut tasks: Vec<_> = (0..3)
            .map(|_| ViewOrder::new(next.clone(), VIEWS, 42))
            .collect();
        // Uneven interleaving, so tasks skip epochs.
        let drawn: Vec<usize> = (0..VIEWS * 20)
            .map(|i| tasks[if i % 11 == 0 { 2 } else { (i / 9) % 2 }].next_view())
            .collect();
        for epoch in drawn.chunks(VIEWS) {
            let mut seen = epoch.to_vec();
            seen.sort_unstable();
            assert_eq!(seen, (0..VIEWS).collect::<Vec<_>>());
        }
        assert_ne!(drawn[..VIEWS], drawn[VIEWS..2 * VIEWS]);

        // Same seed, one task: identical order.
        let mut single = ViewOrder::new(Arc::default(), VIEWS, 42);
        assert!(drawn.iter().all(|&view| view == single.next_view()));
    }
}
